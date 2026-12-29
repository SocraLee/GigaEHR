"""Pathology-image features computed by the PRISM2 service."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from harness.method.experts import expert_multimodal_request
from harness.method.features import FeatureSpec, referenced_spec_names
from harness.method.multimodal.contracts import VisionQuery
from harness.method.multimodal.provider import MultimodalFeatureProvider
from harness.utils.llm import resolve_model


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:64]


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


@dataclass
class VisionRequestRecord:
    request_id: str
    feature_name: str
    question: str
    output_kind: str
    mode: str
    perception_scope: str
    categories: list[str]
    options: list[list[str]]
    unsupported_option: str
    rationale: str
    request_step: int
    activation_step: int
    model_name: str
    status: str = "pending"
    job_id: str = ""
    query_hash: str = ""
    materialization_path: str = ""

    def to_query(self) -> VisionQuery:
        query = VisionQuery(
            request_id=self.request_id,
            modality="pathology_image",
            feature_name=self.feature_name,
            question=self.question,
            output_kind=self.output_kind,
            request_step=self.request_step,
            activation_step=self.activation_step,
            rationale=self.rationale,
            categories=tuple(self.categories),
            unsupported_option=self.unsupported_option,
            model_name=self.model_name,
            mode=self.mode,
            perception_scope=self.perception_scope,
            options=tuple(tuple(item) for item in self.options),
        )
        query.validate()
        return query


class VisionFeatureProvider(MultimodalFeatureProvider):
    modality = "pathology_image"

    def __init__(self, provider_cfg, task_cfg, splits, run_dir: str | Path, model: str, backend):
        self.cfg = provider_cfg
        self.task_cfg = task_cfg
        self.splits = splits
        self.model = resolve_model(model)
        self.backend = backend
        self.provider_id = provider_cfg.id or "pathology_vision"
        self.root = Path(run_dir) / "multimodal" / self.provider_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root / "requests.json"
        self.requests: list[VisionRequestRecord] = []
        self.expert_audits: list[dict] = []
        if self.ledger_path.is_file():
            saved = json.loads(self.ledger_path.read_text())
            for raw in saved.get("requests", []):
                raw = dict(raw)
                raw.setdefault("perception_scope", "global")
                self.requests.append(VisionRequestRecord(**raw))
            self.expert_audits = list(saved.get("expert_audits", []))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-feature-batch")
        self._jobs = {}

    def _save(self) -> None:
        _atomic_json(self.ledger_path, {
            "schema_version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "provider_id": self.provider_id,
            "modality": self.modality,
            "model_name": self.model,
            "requests": [asdict(request) for request in self.requests],
            "expert_audits": self.expert_audits,
        })

    def _due_request(self, step: int) -> bool:
        return (
            step >= self.cfg.start_step
            and (step - self.cfg.start_step) % self.cfg.request_every == 0
            and len(self.requests) < self.cfg.total_budget
        )

    def _development_case_ids(self) -> list[str]:
        return [str(case.id) for case in list(self.splits.train) + list(self.splits.val)]

    def _restore_jobs(self, step: int) -> None:
        """Resume unfinished requests of the ledger, grouped by activation step (never before `step`)."""
        grouped: dict[int, list[VisionRequestRecord]] = {}
        for record in self.requests:
            resumable = record.status in {
                "pending", "queued", "running", "completed", "failed",
            }
            # active records only if their activation step is not before the current step
            resumable = resumable or (
                record.status == "active" and record.activation_step >= step
            )
            if resumable:
                grouped.setdefault(max(step, record.activation_step), []).append(record)
        case_ids = self._development_case_ids()
        for activation, records in grouped.items():
            if activation not in self._jobs:
                self._jobs[activation] = self._executor.submit(
                    self._resume_materialization, records, case_ids,
                )

    def start_due(self, step: int, graph) -> None:
        self._restore_jobs(step)
        if not self._due_request(step):
            return
        activation = step + self.cfg.result_lag
        if activation in self._jobs:
            return
        count = min(self.cfg.questions_per_batch, self.cfg.total_budget - len(self.requests))
        past = [{
            "feature_name": request.feature_name,
            "meaning": request.question,
            "answer_space": request.categories or ["continuous yes/no score"],
            "clinical_purpose": request.rationale[:400],
            "status": request.status,
        } for request in self.requests]
        case_ids = self._development_case_ids()
        self._jobs[activation] = self._executor.submit(
            self._propose_and_materialize,
            step,
            activation,
            graph.to_dict(),
            past,
            count,
            case_ids,
        )

    def _propose_and_materialize(self, step, activation, graph, past, count, case_ids):
        capability = self.cfg.capabilities or self.backend.capabilities
        result = expert_multimodal_request(
            task=self.task_cfg.cohort.label_def,
            decisions=self.task_cfg.cohort.decisions,
            graph=graph,
            prior_requests=past,
            modality=capability,
            number=count,
            model=self.model,
            request_guidance=(
                "For a binary image request, write a direct yes/no question suitable for "
                "P(Yes) scoring.",
                "Classify each request as global perception or local H&E-visible feature. "
                "Do not request a molecular, IHC, PD-L1, treatment, or metadata fact.",
            ),
            request_schema_extra={"perception_scope": "global|local"},
        )
        self._record_expert(result, phase="question-planning", step=step)
        records = self._normalize(result.questions, step, activation, count)
        self.requests.extend(records)
        self._save()
        self._resume_materialization(records, case_ids)
        return records

    def _resume_materialization(self, records, case_ids) -> list[VisionRequestRecord]:
        for record in records:
            local_path = Path(record.materialization_path) if record.materialization_path else None
            if record.status in {"completed", "active"} and local_path and local_path.is_file():
                continue
            query = record.to_query()
            self.backend.validate_query(query)
            try:
                if not record.job_id or record.status in {"pending", "failed"}:
                    job = self.backend.submit(query, case_ids, "development")
                    record.job_id = job.job_id
                else:
                    job = self.backend.poll(record.job_id)
                record.query_hash = query.fingerprint()
                record.status = job.status
                self._save()
                deadline = time.monotonic() + self.cfg.job_timeout_s
                while job.status in ("queued", "running"):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"PRISM2 job {job.job_id} exceeded {self.cfg.job_timeout_s}s"
                        )
                    time.sleep(1.0)
                    job = self.backend.poll(job.job_id)
                    record.status = job.status
                    self._save()
                if job.status != "completed":
                    raise RuntimeError(f"PRISM2 job {job.job_id} failed: {job.error}")
                artifact = self.backend.collect(job.job_id)
                source = json.loads(Path(artifact.artifact_path).read_text())
                local_path = self.root / "materializations" / f"{record.request_id}.json"
                _atomic_json(local_path, {
                    **source,
                    "service_result": artifact.to_dict(),
                    "sealed_materialized": False,
                })
                record.materialization_path = str(local_path.resolve())
                record.status = "completed"
                self._save()
            except Exception:
                record.status = "failed"
                self._save()
                raise
        return records

    def _normalize(self, proposed, step: int, activation: int, count: int) -> list[VisionRequestRecord]:
        records = []
        used = {_slug(request.feature_name) for request in self.requests}
        for item in proposed:
            if len(records) >= count:
                break
            requested = str(item.get("feature_name", "")).strip()
            question = str(item.get("question", "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            schema = str(item.get("schema", "binary"))
            perception_scope = str(item.get("perception_scope", "global")).strip().lower()
            if perception_scope not in ("global", "local"):
                continue
            if not requested or not question or not rationale:
                continue
            name = "vision_" + _slug(requested).removeprefix("vision_")
            if _slug(name) in used:
                continue
            used.add(_slug(name))
            request_id = f"step{step:02d}_{len(records):02d}_{_slug(name)}"
            if schema == "binary":
                output_kind, mode, categories, options, unsupported = (
                    "numeric", "yes_no_score", [], [], ""
                )
            else:
                categories = list(dict.fromkeys(
                    str(value).strip() for value in (item.get("categories") or [])
                    if str(value).strip()
                ))
                categories = categories[:9]
                if len(categories) < 2:
                    continue
                unsupported = "unsupported"
                if unsupported not in categories:
                    categories.append(unsupported)
                codes = "ABCDEFGHIJ"
                options = [[codes[index], value] for index, value in enumerate(categories)]
                output_kind, mode = "categorical", "multiple_choice"
            record = VisionRequestRecord(
                request_id=request_id,
                feature_name=name,
                question=question,
                output_kind=output_kind,
                mode=mode,
                perception_scope=perception_scope,
                categories=categories,
                options=options,
                unsupported_option=unsupported,
                rationale=rationale,
                request_step=step,
                activation_step=activation,
                model_name="paige-ai/Prism2",
            )
            try:
                self.backend.validate_query(record.to_query())
            except ValueError as exc:
                print(f"[vision] question {name} dropped: {exc}")
                continue
            records.append(record)
        if len(records) < count:
            print(f"[vision] step {step}: {len(records)} of {count} questions kept")
        return records

    def activate_due(self, step: int, graph, registry, train, val, decisions) -> list:
        future = self._jobs.get(step)
        if future is None:
            return []
        records = future.result()
        if not records:
            return []
        specs = []
        for record in records:
            spec = FeatureSpec(
                name=record.feature_name,
                kind="external",
                source="vision-vlm",
                hypothesis=record.rationale,
                explanation=record.question,
                materialization_path=record.materialization_path,
                value_kind=record.output_kind,
                categories=tuple(record.categories),
                aggregation=record.mode,
                model_name=record.model_name,
                question=record.question,
            )
            registry.add(spec)
            registry.inject_one(spec, train, val)
            record.status = "active"
            specs.append(spec)
        self._save()
        return self._integration_proposals(step, graph, specs, train, decisions)

    def prepare_delivery(self, graph, archive, sealed) -> None:
        names = referenced_spec_names(graph, archive)
        records = [request for request in self.requests if request.feature_name in names]
        if not records:
            return
        token_name = self.cfg.delivery_token_env
        token = os.environ.get(token_name, "") if token_name else ""
        if not token:
            raise RuntimeError("sealed vision delivery requires configured delivery_token_env")
        case_ids = [str(case.id) for case in sealed]
        for record in records:
            development_path = Path(record.materialization_path)
            development = json.loads(development_path.read_text())
            if development.get("sealed_materialized"):
                if not set(case_ids) <= set(development["values"]):
                    raise RuntimeError("the sealed cases changed since the last delivery; start a new run")
                record.status = "delivered"
                continue
            query = record.to_query()
            job = self.backend.submit(query, case_ids, "sealed", delivery_token=token)
            deadline = time.monotonic() + self.cfg.job_timeout_s
            while job.status in ("queued", "running"):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"sealed PRISM2 job {job.job_id} exceeded {self.cfg.job_timeout_s}s")
                time.sleep(1.0)
                job = self.backend.poll(job.job_id)
            if job.status != "completed":
                raise RuntimeError(f"sealed PRISM2 job {job.job_id} failed: {job.error}")
            sealed_result = self.backend.collect(job.job_id)
            sealed_payload = json.loads(Path(sealed_result.artifact_path).read_text())
            overlap = set(development.get("values", {})) & set(sealed_payload.get("values", {}))
            if overlap:
                raise RuntimeError("development/sealed PRISM2 artifacts overlap")
            development.setdefault("values", {}).update(sealed_payload.get("values", {}))
            development_coverage = development.get("coverage") or {}
            sealed_coverage = sealed_payload.get("coverage") or {}
            all_values = development["values"]
            development["coverage"] = {
                "development": development_coverage,
                "sealed": sealed_coverage,
                "total": {
                    "requested": len(all_values),
                    "observed": sum(value is not None for value in all_values.values()),
                    "missing": sum(value is None for value in all_values.values()),
                },
            }
            development["sealed_materialized"] = True
            _atomic_json(development_path, development)
            record.status = "delivered"
        self._save()

    def close(self) -> None:
        super().close()
        self.backend.close()
