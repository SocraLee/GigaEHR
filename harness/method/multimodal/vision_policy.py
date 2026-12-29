"""Checks that a pathology question can be answered from H&E images."""

from __future__ import annotations

from harness.method.multimodal.contracts import MultimodalQuery, VisionQuery


NON_HE_VISUAL_TERMS = (
    "egfr", "alk", "kras", "ros1", "braf", "ntrk", "mutation", "molecular",
    "pd-l1", "pdl1", "tps", "immunohistochem", "ihc", "ttf-1", "napsin",
    "p40", "p63",
)


def validate_he_query(query: MultimodalQuery) -> VisionQuery:
    if not isinstance(query, VisionQuery):
        raise TypeError("PRISM2 accepts VisionQuery only")
    query.validate()
    lowered = query.question.lower()
    blocked = [term for term in NON_HE_VISUAL_TERMS if term in lowered]
    if blocked:
        raise ValueError(
            "question requests information unavailable in H&E: "
            + ", ".join(sorted(set(blocked)))
        )
    return query
