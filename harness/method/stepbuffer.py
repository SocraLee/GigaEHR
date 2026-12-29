"""Signatures of the rejected edits, skipped in later steps."""
from __future__ import annotations

from harness.method.proposer import Proposal


class StepBuffer:
    def __init__(self) -> None:
        self._skip: set[str] = set()

    def reject(self, proposals: list[Proposal]) -> None:
        for p in proposals:
            self._skip.add(p.signature())

    @property
    def skip(self) -> set[str]:
        return self._skip
