"""Read a guideline into a task-specific brief with quoted evidence (one LLM call)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


PROMPT_VERSION = "task-guideline-brief-v1"


@dataclass
class GuidelineSource:
    page: str = ""
    section: str = ""
    quote: str = ""
    relevance: str = ""


@dataclass
class GuidelineBrief:
    sources: list[GuidelineSource] = field(default_factory=list)
    task_relevance: str = ""
    decision_logic: list[str] = field(default_factory=list)
    clinical_concepts: list[str] = field(default_factory=list)
    decision_mapping: dict[str, str] = field(default_factory=dict)
    exceptions_and_missing_information: list[str] = field(default_factory=list)
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "GuidelineBrief":
        value = dict(value or {})
        value["sources"] = [GuidelineSource(**s) for s in value.get("sources", [])]
        return cls(**{k: v for k, v in value.items() if k in cls.__dataclass_fields__})

    def compiler_text(self) -> str:
        """Brief as plain text for the feature-selection and graph-building prompts."""
        lines = ["TASK-SPECIFIC GUIDELINE BRIEF"]
        for source in self.sources:
            loc = ", ".join(x for x in (f"page {source.page}" if source.page else "",
                                         f"section {source.section}" if source.section else "") if x)
            lines.append(f"SOURCE [{loc or 'location not stated'}]: {source.quote}")
            lines.append(f"RELEVANCE: {source.relevance}")
        if self.task_relevance:
            lines.append(f"TASK RELEVANCE: {self.task_relevance}")
        if self.decision_logic:
            lines.append("DECISION LOGIC:\n- " + "\n- ".join(self.decision_logic))
        if self.clinical_concepts:
            lines.append("RELATED CLINICAL CONCEPTS/FEATURES: " + ", ".join(self.clinical_concepts))
        if self.decision_mapping:
            lines.append("DECISION MAPPING:\n" + "\n".join(
                f"- {decision}: {logic}" for decision, logic in self.decision_mapping.items()
            ))
        if self.exceptions_and_missing_information:
            lines.append("EXCEPTIONS / REQUIRED MISSING INFORMATION:\n- " +
                         "\n- ".join(self.exceptions_and_missing_information))
        return "\n\n".join(lines)


def _extract_json(text: str) -> dict:
    if "```" in text:
        chunks = text.split("```")
        text = next((c.removeprefix("json").strip() for c in chunks if "{" in c), text)
    start = text.find("{")
    if start < 0:
        raise ValueError("guideline reader returned no JSON object")
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("guideline reader returned incomplete JSON")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def read_guideline_for_task(cfg, *, client=None) -> tuple[GuidelineBrief | None, str]:
    """(brief, full guideline text), or (None, "") if no guideline is configured.

    Quotes that do not occur in the text are dropped; page and section labels are not checked.
    """
    path_value = str(getattr(cfg, "guideline_path", "") or "")
    if not path_value:
        return None, ""
    root = Path(__file__).resolve().parents[2]        # repo root
    path = Path(path_value)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise FileNotFoundError(f"configured guideline does not exist: {path}")
    source_text = path.read_text()

    from harness.utils.llm import chat, resolve_model

    system = (
        "You are an evidence-grounded clinical guideline reader. First identify the exact source "
        "pages/sections and verbatim quotations relevant to the requested decision task, and explain "
        "why each source is related. Only after that, synthesize the applicable decision logic, related "
        "clinical concepts/features, and how the logic maps to the allowed decision classes. Do not use "
        "outside medical knowledge and do not invent page numbers, section names, quotations, features, "
        "or recommendations. If the source lacks page metadata, use an empty page string. Reply ONLY JSON."
    )
    user = f"""TASK
Name: {cfg.name}
Clinical setting: {cfg.cohort.label_def or cfg.cohort.disease}
Index time: {cfg.cohort.index_def}
Allowed decisions: {list(cfg.cohort.decisions)}

Return exactly:
{{
  "sources": [{{"page":"", "section":"", "quote":"verbatim source text", "relevance":"..."}}],
  "task_relevance":"...",
  "decision_logic":["..."],
  "clinical_concepts":["..."],
  "decision_mapping":{{"<allowed decision>":"guideline-supported logic"}},
  "exceptions_and_missing_information":["..."]
}}

GUIDELINE SOURCE
{source_text}
"""
    raw = chat(client, system, user, resolve_model(getattr(cfg, "model", "")))
    brief = GuidelineBrief.from_dict(_extract_json(raw))
    source_norm = _norm(source_text)
    verified = []
    for source in brief.sources:
        if source.quote and _norm(source.quote) in source_norm:
            verified.append(source)
    brief.sources = verified
    if not brief.sources:
        raise ValueError("guideline reader supplied no verifiable source quotation")
    allowed = set(cfg.cohort.decisions)
    brief.decision_mapping = {k: v for k, v in brief.decision_mapping.items() if k in allowed}
    return brief, source_text
