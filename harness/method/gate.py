"""Scores graphs and compares a candidate with the current graph on validation."""
from __future__ import annotations

from dataclasses import dataclass

from harness.engine.runtime import Evaluator, edge_purity_auroc
from harness.engine.ir import DecisionGraph
from harness.utils.types import Case


@dataclass
class GateResult:
    accept: bool       # val score not lower and, for bacc, at least one case corrected; not used by the search loop
    val_before: float
    val_after: float
    wins: int          # val cases corrected by the candidate
    losses: int        # val cases broken by the candidate


class Gate:
    """Validation scores in one metric.

    bacc: balanced accuracy of the decisions. auroc: AUROC of the terminal-edge purity fitted on train
    (macro one-vs-rest for multiclass).
    """

    def __init__(self, val: list[Case], train: list[Case] | None = None, metric: str = "bacc",
                 decisions: list[str] | None = None) -> None:
        self._val = val
        self._train = list(train or [])
        self._decisions = list(decisions or sorted({c.label for c in val}))
        self._metric = metric if (metric == "auroc" and self._train
                                  and len(self._decisions) >= 2) else "bacc"
        self._ev = Evaluator()

    @property
    def metric(self) -> str:
        """The metric in use; auroc becomes bacc without train cases or with fewer than two decisions."""
        return self._metric

    def score(self, graph: DecisionGraph, cases: list[Case] | None = None) -> float:
        """Score in the gate metric on `cases` (default: validation)."""
        if self._metric == "auroc":
            return self.edge_auroc(graph, cases)
        return self._ev.score(self._ev.evaluate(graph, self._val if cases is None else cases))

    def edge_auroc(self, graph: DecisionGraph, cases: list[Case] | None = None) -> float:
        """AUROC on `cases` (default: validation) of the terminal-edge purity fitted on train."""
        cases = self._val if cases is None else cases
        return edge_purity_auroc(graph, self._train, cases, self._decisions)

    def consider(self, current: DecisionGraph, candidate: DecisionGraph) -> GateResult:
        cur = self._ev.evaluate(current, self._val)
        cand = self._ev.evaluate(candidate, self._val)
        if self._metric == "auroc":
            before, after = self.edge_auroc(current), self.edge_auroc(candidate)
        else:
            before, after = self._ev.score(cur), self._ev.score(cand)
        was = {r.id: r.correct for r in cur}
        wins = sum(1 for r in cand if r.correct and not was[r.id])
        losses = sum(1 for r in cand if not r.correct and was[r.id])
        accept = (after >= before) and (wins > 0 or self._metric == "auroc")
        return GateResult(accept, before, after, wins, losses)
