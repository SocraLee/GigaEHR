"""Job submission and lookup, used by the HTTP routes."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

from harness.method.multimodal.contracts import ModalityResult, VisionQuery, query_from_dict
from harness.method.multimodal.vision_policy import validate_he_query
from services.prism2.inference import Prism2InferenceEngine
from services.prism2.job_store import JobStore
from services.prism2.worker import Worker


def _model_revision(*directories: Path) -> str:
    """16-character hash of the model files: path, size, mtime, and the content of the config files."""
    digest = hashlib.sha256()
    for directory in directories:
        resolved = directory.resolve()
        digest.update(str(resolved).encode())
        if not resolved.is_dir():
            digest.update(b"<missing>")
            continue
        for path in sorted(item for item in resolved.rglob("*") if item.is_file()):
            stat = path.stat()
            digest.update(str(path.relative_to(resolved)).encode())
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
            if path.name in {"config.json", "generation_config.json", "model.safetensors.index.json"}:
                digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


class Prism2Service:
    def __init__(self, settings, *, engine=None):
        self.settings = settings
        self.settings.job_root.mkdir(parents=True, exist_ok=True)
        self.store = JobStore(self.settings.job_root / "jobs.sqlite")
        self.engine = engine or Prism2InferenceEngine(settings)
        self.worker = Worker(
            self.store,
            self.engine,
            self.settings.job_root / "artifacts",
            poll_interval_s=self.settings.poll_interval_s,
        )

    def start(self) -> None:
        self.worker.start()

    def stop(self) -> None:
        self.worker.stop()
        self.store.close()

    def submit(self, payload: dict, delivery_token: str = ""):
        query = query_from_dict(payload.get("query") or {})
        if not isinstance(query, VisionQuery):
            raise TypeError("PRISM2 service accepts VisionQuery only")
        validate_he_query(query)
        dataset_id = str(payload.get("dataset_id") or "")
        scope = str(payload.get("scope") or "")
        if scope not in ("development", "sealed"):
            raise ValueError("scope must be development or sealed")
        case_ids = [str(case_id) for case_id in (payload.get("case_ids") or [])]
        if not case_ids or len(case_ids) != len(set(case_ids)):
            raise ValueError("case_ids must be a non-empty unique list")
        query_hash = query.fingerprint()
        if scope == "sealed":
            configured = self.settings.delivery_token
            if not configured or not hmac.compare_digest(delivery_token, configured):
                raise PermissionError("invalid sealed delivery token")
            if not self.store.has_completed_development(dataset_id, query_hash):
                raise PermissionError("sealed query has no completed frozen development predecessor")
        manifest = self.settings.manifest(dataset_id, scope)
        manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
        model_revision = _model_revision(
            self.settings.model_dir, self.settings.text_decoder_dir,
        )
        cache_key = hashlib.sha256(json.dumps({
            "query_hash": query_hash,
            "dataset_id": dataset_id,
            "scope": scope,
            "case_ids": sorted(case_ids),
            "manifest_hash": manifest_hash,
            "model_revision": model_revision,
        }, sort_keys=True).encode()).hexdigest()
        return self.store.create(
            cache_key=cache_key,
            request_id=query.request_id,
            modality=query.modality,
            dataset_id=dataset_id,
            scope=scope,
            query_hash=query_hash,
            manifest_hash=manifest_hash,
            model_revision=model_revision,
            query=query.to_dict(),
            case_ids=case_ids,
            manifest_path=str(manifest.resolve()),
        )

    def job(self, job_id: str):
        return self.store.get(job_id)

    def result(self, job_id: str) -> ModalityResult:
        job = self.store.get(job_id)
        if job.status != "completed":
            raise RuntimeError(f"job {job_id} is {job.status}")
        return ModalityResult(**json.loads(Path(job.result_path).read_text()))
