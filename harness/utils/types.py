"""Value types shared by the dataset, engine and method code."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def positive_of(decisions: list[str]) -> str:
    """The decision named pos, positive, yes or true, else the last one."""
    return next((x for x in decisions if x.upper() in ("POS", "POSITIVE", "YES", "TRUE")), decisions[-1])


@dataclass
class Case:
    """One case: scalar features, label and event history.

    features: raw and created scalars; a missing value has no key.
    history: {stream: [(hours_before_t0, value), ...]}, oldest first; hours are negative after t0.
    """
    id: str
    features: dict[str, Any]
    label: str
    history: dict[str, list] = field(default_factory=dict)


@dataclass
class CaseResult:
    """Output of a decision graph on one case."""
    id: str
    label: str
    predicted: Optional[str]
    correct: bool
    path: list[str] = field(default_factory=list)   # node ids visited, in order
    features: dict[str, Any] = field(default_factory=dict)
    history: dict = field(default_factory=dict)      # same layout as Case.history


@dataclass
class Result:
    """Output of one method on one experiment."""
    method: str
    metrics: dict
    artifacts: dict = field(default_factory=dict)  # {name: path}
    series: list = field(default_factory=list)     # [(step, validation score), ...]
