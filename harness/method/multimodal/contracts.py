"""Query, job and result records exchanged with the modality services."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


Scope = Literal["development", "sealed"]
OutputKind = Literal["numeric", "categorical"]
JobStatus = Literal["queued", "running", "completed", "failed"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(kw_only=True)
class MultimodalQuery:
    """One feature request to a modality service."""

    request_id: str
    modality: str
    feature_name: str
    question: str
    output_kind: OutputKind
    request_step: int
    activation_step: int
    rationale: str = ""
    categories: tuple[str, ...] = ()
    unsupported_option: str = ""
    model_name: str = ""
    schema_version: int = 1

    def validate(self) -> None:
        if not self.request_id or not self.modality or not self.feature_name or not self.question:
            raise ValueError("query requires request_id, modality, feature_name, and question")
        if self.output_kind not in ("numeric", "categorical"):
            raise ValueError(f"unsupported output_kind {self.output_kind!r}")
        if self.output_kind == "categorical" and len(self.categories) < 2:
            raise ValueError("categorical query requires at least two categories")
        if self.activation_step < self.request_step:
            raise ValueError("activation_step must be at or after request_step")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = self.to_dict()
        for key in ("request_id", "request_step", "activation_step"):
            payload.pop(key, None)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(kw_only=True)
class VisionQuery(MultimodalQuery):
    mode: Literal["yes_no_score", "multiple_choice"] = "yes_no_score"
    perception_scope: Literal["global", "local"] = "global"
    options: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        super().validate()
        if self.modality != "pathology_image":
            raise ValueError("VisionQuery modality must be pathology_image")
        if self.perception_scope not in ("global", "local"):
            raise ValueError("perception_scope must be global or local")
        if self.mode == "yes_no_score" and self.output_kind != "numeric":
            raise ValueError("yes_no_score requires numeric output")
        if self.mode == "multiple_choice":
            if self.output_kind != "categorical" or not (2 <= len(self.options) <= 10):
                raise ValueError("multiple_choice requires 2-10 options and categorical output")
            codes = [code for code, _ in self.options]
            if len(codes) != len(set(codes)):
                raise ValueError("multiple-choice option codes must be unique")


@dataclass(kw_only=True)
class ModalityJob:
    job_id: str
    request_id: str
    modality: str
    dataset_id: str
    scope: Scope
    query_hash: str
    manifest_hash: str
    model_revision: str
    status: JobStatus = "queued"
    attempts: int = 0
    submitted_at: str = field(default_factory=_now)
    started_at: str = ""
    completed_at: str = ""
    result_path: str = ""
    error: str = ""
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(kw_only=True)
class ModalityResult:
    job_id: str
    request_id: str
    modality: str
    feature_name: str
    output_kind: OutputKind
    artifact_path: str
    checksum: str
    case_count: int
    model_name: str
    model_revision: str
    prompt_hash: str
    scope: Scope
    observed_case_count: int = 0
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_from_dict(raw: dict[str, Any]) -> MultimodalQuery:
    data = dict(raw)
    data["categories"] = tuple(data.get("categories") or ())
    if data.get("modality") == "pathology_image":
        data["options"] = tuple(tuple(item) for item in (data.get("options") or ()))
        query: MultimodalQuery = VisionQuery(**data)
    else:
        query = MultimodalQuery(**data)
    query.validate()
    return query
