"""PRISM2 inference from local model files and precomputed tile embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

from harness.method.multimodal.contracts import ModalityJob, ModalityResult, VisionQuery, query_from_dict


REQUIRED_MANIFEST_COLUMNS = {"case_id", "embedding_id", "embedding_path"}
ALLOWED_MANIFEST_COLUMNS = REQUIRED_MANIFEST_COLUMNS | {"slide_id"}


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def _parse_choice(raw: str, options: tuple[tuple[str, str], ...]) -> tuple[str | None, str | None]:
    text = str(raw or "").strip()
    allowed = {code: label for code, label in options}
    match = re.match(
        r"^(?:answer|choice|option)?\s*[:\-]?\s*[\(\[]?([A-J])(?:[\)\].,:;\s\-]|$)",
        text,
        re.I,
    )
    if match and match.group(1).upper() in allowed:
        code = match.group(1).upper()
        return code, allowed[code]
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    matches = [
        (code, label) for code, label in options
        if normalized == re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
        or normalized.startswith(re.sub(r"[^a-z0-9]+", " ", label.lower()).strip() + " ")
    ]
    return matches[0] if len(matches) == 1 else (None, None)


class Prism2InferenceEngine:
    def __init__(self, settings):
        self.settings = settings
        self._model = None
        self._processor = None

    def _prepare_model(self):
        if self._model is not None:
            return self._model, self._processor
        import torch
        from transformers import AutoConfig, AutoModel, AutoProcessor

        config = AutoConfig.from_pretrained(
            self.settings.model_dir, trust_remote_code=True, local_files_only=True,
        )
        config.text_decoder_model_id = str(self.settings.text_decoder_dir)
        self._model = AutoModel.from_pretrained(
            self.settings.model_dir,
            config=config,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype="auto",
        ).cuda().eval()
        self._processor = AutoProcessor.from_pretrained(
            self.settings.model_dir, trust_remote_code=True, local_files_only=True,
        )
        return self._model, self._processor

    def _manifest_rows(self, manifest_path: str, case_ids: list[str]) -> list[dict]:
        import polars as pl

        frame = pl.read_parquet(manifest_path)
        columns = set(frame.columns)
        unexpected = columns - ALLOWED_MANIFEST_COLUMNS
        if unexpected:
            raise ValueError(
                "embedding manifest contains non-allowlisted columns: "
                + ", ".join(sorted(unexpected))
            )
        if not REQUIRED_MANIFEST_COLUMNS <= columns:
            raise ValueError("embedding manifest lacks required columns")
        if frame["case_id"].n_unique() != frame.height:
            raise ValueError("embedding manifest must contain one row per case_id")
        requested = list(dict.fromkeys(str(case_id) for case_id in case_ids))
        selected = frame.filter(pl.col("case_id").cast(pl.String).is_in(requested))
        if selected.height == 0:
            raise ValueError("none of the requested case IDs have an available embedding")
        return selected.sort("case_id").select(*sorted(REQUIRED_MANIFEST_COLUMNS)).to_dicts()

    @staticmethod
    def _prompt(query: VisionQuery) -> str:
        if query.mode == "yes_no_score":
            return query.question
        lines = [query.question, "Options:"]
        lines.extend(f"{code}. {label}" for code, label in query.options)
        return "\n".join(lines)

    def run(self, job: ModalityJob, query_raw: dict, case_ids: list[str], manifest_path: str, output: Path) -> ModalityResult:
        import torch
        from safetensors.torch import load_file

        query = query_from_dict(query_raw)
        if not isinstance(query, VisionQuery):
            raise TypeError("PRISM2 service accepts VisionQuery only")
        rows = self._manifest_rows(manifest_path, case_ids)
        model, processor = self._prepare_model()
        available = {str(row["case_id"]) for row in rows}
        values = {str(case_id): None for case_id in case_ids}
        audits = [{
            "case_id": str(case_id),
            "embedding_id": None,
            "value": None,
            "option_code": "",
            "raw_answer": "",
            "status": "missing_embedding",
        } for case_id in case_ids if str(case_id) not in available]
        prompt = self._prompt(query)
        for row in rows:
            tiles = load_file(row["embedding_path"])["tile_embeddings"]
            batch = processor(tile_embeddings=[tiles]).to("cuda")
            if query.mode == "yes_no_score":
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    value = float(model.yes_no_score(
                        tile_embeddings=batch["tile_embeddings"],
                        attention_mask=batch["attention_mask"],
                        question=query.question,
                    ).item())
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"invalid yes/no probability for {row['case_id']}: {value}")
                raw, option_code = "", ""
            else:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = model.get_response(
                        **batch, prompt=prompt, max_new_tokens=20, do_sample=False,
                    )[0]
                option_code, value = _parse_choice(raw, query.options)
                if value is None:
                    value = query.unsupported_option or None
            values[str(row["case_id"])] = value
            audits.append({
                "case_id": str(row["case_id"]),
                "embedding_id": str(row["embedding_id"]),
                "value": value,
                "option_code": option_code,
                "raw_answer": raw,
                "status": "observed",
            })
        payload = {
            "schema_version": 1,
            "request": query.to_dict(),
            "scope": job.scope,
            "values": values,
            "audits": audits,
            "coverage": {
                "requested": len(case_ids),
                "observed": len(rows),
                "missing": len(case_ids) - len(rows),
            },
            "sealed_materialized": job.scope == "sealed",
        }
        _atomic_json(output, payload)
        checksum = hashlib.sha256(output.read_bytes()).hexdigest()
        return ModalityResult(
            job_id=job.job_id,
            request_id=query.request_id,
            modality=query.modality,
            feature_name=query.feature_name,
            output_kind=query.output_kind,
            artifact_path=str(output.resolve()),
            checksum=checksum,
            case_count=len(values),
            observed_case_count=len(rows),
            model_name=str(self.settings.model_dir),
            model_revision=job.model_revision,
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
            scope=job.scope,
        )
