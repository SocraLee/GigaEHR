"""Interface of a modality backend."""

from __future__ import annotations

from typing import Protocol, Sequence

from harness.method.multimodal.contracts import (
    ModalityJob,
    ModalityResult,
    MultimodalQuery,
    Scope,
)


class ModalityBackend(Protocol):
    backend_id: str
    modality: str
    capabilities: str

    def validate_query(self, query: MultimodalQuery) -> None: ...

    def submit(
        self,
        query: MultimodalQuery,
        case_ids: Sequence[str],
        scope: Scope,
        *,
        delivery_token: str = "",
    ) -> ModalityJob: ...

    def poll(self, job_id: str) -> ModalityJob: ...

    def collect(self, job_id: str) -> ModalityResult: ...
