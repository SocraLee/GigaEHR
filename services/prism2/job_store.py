"""SQLite store of jobs, one row per cache key."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from harness.method.multimodal.contracts import ModalityJob


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                cache_key TEXT UNIQUE NOT NULL,
                job_json TEXT NOT NULL,
                query_json TEXT NOT NULL,
                case_ids_json TEXT NOT NULL,
                manifest_path TEXT NOT NULL
            )
        """)
        self._conn.commit()
        self.recover_running()

    def create(
        self,
        *,
        cache_key: str,
        request_id: str,
        modality: str,
        dataset_id: str,
        scope: str,
        query_hash: str,
        manifest_hash: str,
        model_revision: str,
        query: dict,
        case_ids: list[str],
        manifest_path: str,
    ) -> ModalityJob:
        with self._lock:
            row = self._conn.execute(
                "SELECT job_json FROM jobs WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row:
                existing = ModalityJob(**json.loads(row[0]))
                if existing.status == "failed":
                    existing.status = "queued"
                    existing.error = ""
                    self._write_job(existing)
                return existing
            job = ModalityJob(
                job_id=uuid.uuid4().hex,
                request_id=request_id,
                modality=modality,
                dataset_id=dataset_id,
                scope=scope,
                query_hash=query_hash,
                manifest_hash=manifest_hash,
                model_revision=model_revision,
            )
            self._conn.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                (
                    job.job_id,
                    cache_key,
                    json.dumps(job.to_dict()),
                    json.dumps(query),
                    json.dumps(case_ids),
                    manifest_path,
                ),
            )
            self._conn.commit()
            return job

    def _write_job(self, job: ModalityJob) -> None:
        self._conn.execute(
            "UPDATE jobs SET job_json = ? WHERE job_id = ?",
            (json.dumps(job.to_dict()), job.job_id),
        )
        self._conn.commit()

    def get(self, job_id: str) -> ModalityJob:
        with self._lock:
            row = self._conn.execute(
                "SELECT job_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if not row:
            raise KeyError(job_id)
        return ModalityJob(**json.loads(row[0]))

    def payload(self, job_id: str) -> tuple[dict, list[str], str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT query_json, case_ids_json, manifest_path FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            raise KeyError(job_id)
        return json.loads(row[0]), json.loads(row[1]), row[2]

    def claim_next(self) -> ModalityJob | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT job_id, job_json FROM jobs "
                "WHERE json_extract(job_json, '$.status') = 'queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if not row:
                self._conn.commit()
                return None
            job = ModalityJob(**json.loads(row[1]))
            job.status = "running"
            job.started_at = _now()
            job.attempts += 1
            self._conn.execute(
                "UPDATE jobs SET job_json = ? WHERE job_id = ?",
                (json.dumps(job.to_dict()), job.job_id),
            )
            self._conn.commit()
            return job

    def complete(self, job_id: str, result_path: str) -> ModalityJob:
        with self._lock:
            job = self.get_unlocked(job_id)
            job.status = "completed"
            job.completed_at = _now()
            job.result_path = result_path
            self._write_job(job)
            return job

    def fail(self, job_id: str, error: str) -> ModalityJob:
        with self._lock:
            job = self.get_unlocked(job_id)
            job.status = "failed"
            job.completed_at = _now()
            job.error = error[:2000]
            self._write_job(job)
            return job

    def get_unlocked(self, job_id: str) -> ModalityJob:
        row = self._conn.execute(
            "SELECT job_json FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if not row:
            raise KeyError(job_id)
        return ModalityJob(**json.loads(row[0]))

    def recover_running(self) -> None:
        with self._lock:
            rows = self._conn.execute("SELECT job_id, job_json FROM jobs").fetchall()
            for job_id, raw in rows:
                job = ModalityJob(**json.loads(raw))
                if job.status == "running":
                    job.status = "queued"
                    job.started_at = ""
                    self._conn.execute(
                        "UPDATE jobs SET job_json = ? WHERE job_id = ?",
                        (json.dumps(job.to_dict()), job_id),
                    )
            self._conn.commit()

    def has_completed_development(self, dataset_id: str, query_hash: str) -> bool:
        with self._lock:
            rows = self._conn.execute("SELECT job_json FROM jobs").fetchall()
        return any(
            (job := ModalityJob(**json.loads(raw))).dataset_id == dataset_id
            and job.query_hash == query_hash
            and job.scope == "development"
            and job.status == "completed"
            for (raw,) in rows
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
