"""Background thread that runs queued jobs one at a time."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path


class Worker:
    def __init__(self, store, engine, artifact_root: str | Path, *, poll_interval_s: float = 0.25):
        self.store = store
        self.engine = engine
        self.artifact_root = Path(artifact_root)
        self.poll_interval_s = poll_interval_s
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="prism2-gpu-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.store.claim_next()
            if job is None:
                self._stop.wait(self.poll_interval_s)
                continue
            try:
                query, case_ids, manifest_path = self.store.payload(job.job_id)
                output = self.artifact_root / job.scope / f"{job.job_id}.json"
                result = self.engine.run(job, query, case_ids, manifest_path, output)
                result_path = self.artifact_root / "results" / f"{job.job_id}.json"
                result_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = result_path.with_suffix(f".json.{os.getpid()}.tmp")
                temporary.write_text(json.dumps(result.to_dict(), indent=2))
                temporary.replace(result_path)
                self.store.complete(job.job_id, str(result_path.resolve()))
            except Exception as error:
                self.store.fail(job.job_id, f"{type(error).__name__}: {error}")

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
