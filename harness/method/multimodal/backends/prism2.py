"""HTTP client for the PRISM2 service."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

from harness.method.multimodal.contracts import (
    ModalityJob,
    ModalityResult,
    MultimodalQuery,
    Scope,
)
from harness.method.multimodal.vision_policy import validate_he_query


class Prism2ServiceBackend:
    backend_id = "prism2"
    modality = "pathology_image"
    capabilities = (
        "H&E whole-slide images, read by PRISM2 from Virchow2 embeddings. The service answers "
        "questions on overall morphology or on local features visible in H&E. It cannot see "
        "molecular findings, protein expression, treatment, history over time, or clinical records."
    )

    def __init__(self, service_url: str, dataset_id: str, *, timeout_s: float = 30.0, client=None):
        if not service_url or not dataset_id:
            raise ValueError("PRISM2 backend requires service_url and dataset_id")
        self.service_url = service_url.rstrip("/")
        self.dataset_id = dataset_id
        if client is None:
            import httpx
            client = httpx.Client(timeout=timeout_s)
        self.client = client

    def validate_query(self, query: MultimodalQuery) -> None:
        validate_he_query(query)

    def submit(
        self,
        query: MultimodalQuery,
        case_ids: Sequence[str],
        scope: Scope,
        *,
        delivery_token: str = "",
    ) -> ModalityJob:
        self.validate_query(query)
        if scope == "sealed" and not delivery_token:
            raise PermissionError("sealed PRISM2 submission requires a delivery token")
        payload = {
            "query": query.to_dict(),
            "dataset_id": self.dataset_id,
            "scope": scope,
            "case_ids": [str(case_id) for case_id in case_ids],
        }
        headers = {"X-Delivery-Token": delivery_token} if delivery_token else {}
        response = self.client.post(f"{self.service_url}/jobs", json=payload, headers=headers)
        response.raise_for_status()
        return ModalityJob(**response.json())

    def poll(self, job_id: str) -> ModalityJob:
        response = self.client.get(f"{self.service_url}/jobs/{job_id}")
        response.raise_for_status()
        return ModalityJob(**response.json())

    def collect(self, job_id: str) -> ModalityResult:
        response = self.client.get(f"{self.service_url}/jobs/{job_id}/result")
        response.raise_for_status()
        result = ModalityResult(**response.json())
        path = Path(result.artifact_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != result.checksum:
            raise RuntimeError(f"PRISM2 artifact checksum mismatch for {job_id}")
        return result

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            close()
