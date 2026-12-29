"""Service settings read from PRISM2_* environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    development_manifest: Path
    sealed_manifest: Path


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    text_decoder_dir: Path
    job_root: Path
    datasets: dict[str, DatasetSpec]
    delivery_token: str
    poll_interval_s: float = 0.25

    @classmethod
    def from_env(cls) -> "Settings":
        registry_path = Path(os.environ["PRISM2_DATASET_REGISTRY"])
        raw = json.loads(registry_path.read_text())
        datasets = {
            dataset_id: DatasetSpec(
                development_manifest=Path(item["development_manifest"]),
                sealed_manifest=Path(item["sealed_manifest"]),
            )
            for dataset_id, item in raw.items()
        }
        return cls(
            model_dir=Path(os.environ.get("PRISM2_MODEL_DIR", "models/Prism2")),
            text_decoder_dir=Path(os.environ.get(
                "PRISM2_TEXT_DECODER_DIR",
                "models/Phi-3-mini-128k-instruct",
            )),
            job_root=Path(os.environ.get(
                "PRISM2_JOB_ROOT",
                "prism2-service-runs",
            )),
            datasets=datasets,
            delivery_token=os.environ.get("PRISM2_DELIVERY_TOKEN", ""),
            poll_interval_s=float(os.environ.get("PRISM2_POLL_INTERVAL_S", "0.25")),
        )

    def manifest(self, dataset_id: str, scope: str) -> Path:
        if dataset_id not in self.datasets:
            raise KeyError(f"unknown dataset_id {dataset_id!r}")
        dataset = self.datasets[dataset_id]
        return dataset.development_manifest if scope == "development" else dataset.sealed_manifest
