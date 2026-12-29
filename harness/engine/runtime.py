"""Run, score and validate decision graphs."""
from __future__ import annotations

from numbers import Real

from harness.engine.ir import MAX_CONCEPT_NODES, TENTATIVE_GATE, DecisionGraph, normalize_concept
from harness.utils.types import Case, CaseResult


def macro_ovr_auroc(labels, probabilities, decisions) -> float:
    """Mean one-vs-rest AUROC over classes with both positives and negatives; 0.5 if there are none.

    probabilities: one row per label, columns in the order of decisions.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(decisions):
        raise ValueError("probabilities must have one column per decision")
    per_class = []
    for index, decision in enumerate(decisions):
        target = (y == decision).astype(int)
        if 0 < target.sum() < len(target):
            per_class.append(float(roc_auc_score(target, scores[:, index])))
    return float(np.mean(per_class)) if per_class else 0.5


def edge_purity_probabilities(graph, fit_cases, score_cases, decisions):
    """Class probabilities from the label mix on the last edge a case takes.

    Returns (rows, n_edges): rows has one list per score case, in the order of decisions; n_edges
    counts the edges seen in fit_cases. Counts are add-one smoothed. An edge not seen in
    fit_cases gives 0.75 to the predicted class and splits the rest evenly, or the class
    frequencies of fit_cases if the prediction is not in decisions.
    """
    decisions = list(decisions)
    counts: dict[str, dict[str, int]] = {}

    def edge_of(case):
        try:
            pred, path = graph.decide(case.features)
        except Exception:
            return None, "__err__"
        edge = f"{path[-2]}->{path[-1]}" if len(path) > 1 else (path[-1] if path else "__root__")
        return pred, edge

    priors = {decision: 0.0 for decision in decisions}
    for case in fit_cases:
        _pred, edge = edge_of(case)
        bucket = counts.setdefault(edge, {decision: 0 for decision in decisions})
        if case.label in bucket:
            bucket[case.label] += 1
            priors[case.label] += 1
    total_fit = sum(priors.values())
    if total_fit:
        priors = {decision: count / total_fit for decision, count in priors.items()}
    else:
        priors = {decision: 1.0 / len(decisions) for decision in decisions}

    rows = []
    for case in score_cases:
        pred, edge = edge_of(case)
        if edge in counts:
            bucket = counts[edge]
            denominator = sum(bucket.values()) + len(decisions)
            rows.append([(bucket[decision] + 1) / denominator for decision in decisions])
        elif pred in decisions:
            remainder = 0.25 / (len(decisions) - 1)
            rows.append([0.75 if decision == pred else remainder for decision in decisions])
        else:
            rows.append([priors[decision] for decision in decisions])
    return rows, len(counts)


def edge_purity_auroc(graph, fit_cases, score_cases, decisions) -> float:
    probabilities, _ = edge_purity_probabilities(graph, fit_cases, score_cases, decisions)
    return macro_ovr_auroc([case.label for case in score_cases], probabilities, decisions)


def _first_categorical_value(sample, features):
    """First (feature, value) in the sample with a non-numeric value, or None."""
    for feature in features:
        for case in sample:
            value = case.features.get(feature)
            if value is not None and not isinstance(value, Real):
                return feature, value
    return None


class Evaluator:
    """Runs a graph over cases and scores the results."""

    def evaluate(self, graph: DecisionGraph, cases: list[Case]) -> list[CaseResult]:
        out: list[CaseResult] = []
        for c in cases:
            pred, path = graph.decide(c.features)
            out.append(CaseResult(
                id=c.id, label=c.label, predicted=pred,
                correct=(pred == c.label), path=path, features=c.features,
                history=getattr(c, "history", {}) or {},
            ))
        return out

    @staticmethod
    def score(results: list[CaseResult]) -> float:
        """Balanced accuracy: mean recall over the classes present in the labels."""
        if not results:
            return 0.0
        tot: dict = {}
        cor: dict = {}
        for r in results:
            tot[r.label] = tot.get(r.label, 0) + 1
            cor[r.label] = cor.get(r.label, 0) + int(r.correct)
        return sum(cor[c] / tot[c] for c in tot) / len(tot)


class Validator:
    def __init__(self, decisions: set[str]) -> None:
        self.decisions = set(decisions)

    @staticmethod
    def _cycle(graph: DecisionGraph) -> str | None:
        """One edge "a -> b" that closes a cycle, or None."""
        WHITE, GREY, BLACK = 0, 1, 2
        colour = dict.fromkeys(graph.nodes, WHITE)
        for root in graph.nodes:
            if colour[root] != WHITE:
                continue
            stack = [(root, iter(graph.successors(root)))]
            colour[root] = GREY
            while stack:
                nid, kids = stack[-1]
                nxt = next(kids, None)
                if nxt is None:
                    colour[nid] = BLACK
                    stack.pop()
                    continue
                if nxt not in colour:
                    continue                       # unknown target, reported in validate()
                if colour[nxt] == GREY:
                    return f"{nid} -> {nxt}"
                if colour[nxt] == WHITE:
                    colour[nxt] = GREY
                    stack.append((nxt, iter(graph.successors(nxt))))
        return None

    def validate(self, graph: DecisionGraph, sample: list[Case]) -> tuple[bool, str]:
        # structural checks
        if graph.entry not in graph.nodes:
            return False, f"entry {graph.entry!r} not in nodes"
        cycle = self._cycle(graph)
        if cycle is not None:
            return False, f"graph has a cycle ({cycle}); routing must always move downstream"
        concept_nodes = [nid for nid, node in graph.nodes.items() if node.concept is not None]
        if len(concept_nodes) > MAX_CONCEPT_NODES:
            return False, (f"graph has {len(concept_nodes)} concept annotations; concepts are reserved for "
                           f"major topology anchors (max {MAX_CONCEPT_NODES})")
        for nid in concept_nodes:
            node = graph.nodes[nid]
            if node.kind == "decision":
                return False, f"decision node {nid!r} should not carry a concept annotation"
            if normalize_concept(node.concept) is None:
                return False, f"node {nid!r} concept must contain a concise name and intent"
        # tentative decisions
        real_decisions = self.decisions - {TENTATIVE_GATE}
        tentative_ids = {i for i, n in graph.nodes.items() if n.kind == "decision" and n.tentative}
        if tentative_ids and TENTATIVE_GATE not in self.decisions:
            return False, "graph has a tentative decision but tentative decisions are not enabled for this run"
        for i in tentative_ids:
            dec = graph.nodes[i].decision
            if not dec or dec not in real_decisions:
                return False, (f"tentative node {i!r} must commit to a real class (got {dec!r}); "
                               f"'lean X' is scored as X")
        if tentative_ids:
            for nid, n in graph.nodes.items():
                for b in n.branches:
                    if b.to in tentative_ids and not (b.note or "").strip():
                        return False, (f"node {nid!r}: an edge to a tentative 'lean' decision must state "
                                       f"what information is needed (missing note)")
                if n.missing_to in tentative_ids:
                    return False, (f"node {nid!r}: routes to a tentative decision via missing_to — use an "
                                   f"explicit DeferForInfo edge that names the needed info")
        for nid, n in graph.nodes.items():
            if n.kind == "test":
                if n.missing_to is None:
                    return False, f"test node {nid!r} has no missing_to route"
                for t in [b.to for b in n.branches] + [n.missing_to]:
                    if t not in graph.nodes:
                        return False, f"node {nid!r} points to unknown node {t!r}"
                if not any(b.op == "else" for b in n.branches):
                    return False, f"test node {nid!r} has no 'else' branch (non-total)"
                for b in n.branches:
                    if b.value_attr is not None and b.op not in ("lt", "le", "gt", "ge", "eq"):
                        return False, (f"test node {nid!r}: attr-vs-attr branch needs a scalar op "
                                       f"(lt/le/gt/ge/eq), got {b.op!r}")
                    if b.op == "between" and b.value_attr is None:
                        v = b.value
                        ok_pair = (isinstance(v, (list, tuple)) and len(v) == 2
                                   and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))
                        if not ok_pair:
                            return False, (f"test node {nid!r}: 'between' branch needs value [lo, hi], "
                                           f"got {v!r}")
            elif n.kind == "score":
                if n.missing_to is None:
                    return False, f"score node {nid!r} has no missing_to route"
                for t in [b.to for b in n.branches] + [n.missing_to]:
                    if t not in graph.nodes:
                        return False, f"node {nid!r} points to unknown node {t!r}"
                if not any(b.op == "else" for b in n.branches):
                    return False, f"score node {nid!r} has no 'else' branch (non-total)"
                if not n.terms:
                    return False, f"score node {nid!r} has no terms"
                bad = _first_categorical_value(sample, [feature for feature, _ in n.terms])
                if bad:
                    return False, (f"score node {nid!r} is numeric-only but feature {bad[0]!r} "
                                   f"contains categorical value {bad[1]!r}")
            elif n.kind == "scorecard":
                if n.missing_to is None:
                    return False, f"scorecard node {nid!r} has no missing_to route"
                for t in [b.to for b in n.branches] + [n.missing_to]:
                    if t not in graph.nodes:
                        return False, f"node {nid!r} points to unknown node {t!r}"
                if not any(b.op == "else" for b in n.branches):
                    return False, f"scorecard node {nid!r} has no 'else' branch (non-total)"
                if len(n.bins) < 3:
                    return False, f"scorecard node {nid!r} needs >=3 bins (got {len(n.bins)})"
                for b in n.bins:
                    sp, pts = b.get("splits", []), b.get("points", [])
                    if not b.get("feature"):
                        return False, f"scorecard node {nid!r} has a bin with no feature"
                    if len(pts) != len(sp) + 1:
                        return False, f"scorecard {nid!r} bin {b.get('feature')!r}: points must be len(splits)+1"
                    if list(sp) != sorted(sp):
                        return False, f"scorecard {nid!r} bin {b.get('feature')!r}: splits must be ascending"
                    d = int(b.get("direction", 0) or 0)   # +1 non-decreasing, -1 non-increasing, 0 free
                    if d > 0 and any(pts[i] > pts[i + 1] for i in range(len(pts) - 1)):
                        return False, (f"scorecard {nid!r} bin {b.get('feature')!r}: direction +1 requires "
                                       f"non-decreasing points, got {pts}")
                    if d < 0 and any(pts[i] < pts[i + 1] for i in range(len(pts) - 1)):
                        return False, (f"scorecard {nid!r} bin {b.get('feature')!r}: direction -1 requires "
                                       f"non-increasing points, got {pts}")
                bad = _first_categorical_value(sample, [b["feature"] for b in n.bins])
                if bad:
                    return False, (f"scorecard node {nid!r} is numeric-only but feature {bad[0]!r} "
                                   f"contains categorical value {bad[1]!r}")
            elif n.kind == "decision":
                if not n.decision:
                    return False, f"decision node {nid!r} has no decision label"
                if n.decision not in real_decisions:
                    return False, (f"{n.decision!r} is neither a node of the graph nor one of the decisions "
                                   f"{sorted(real_decisions)}")
            else:
                return False, f"node {nid!r} has unknown kind {n.kind!r}"

        # run on the sample cases
        try:
            for r in Evaluator().evaluate(graph, sample):
                if r.predicted is None:
                    return False, f"crash/None decision on case {r.id}"
        except Exception as exc:
            return False, f"smoke run raised {type(exc).__name__}: {exc}"
        return True, "ok"


def edge_purity_metrics(graph, dev, sealed, decisions) -> dict:
    """Sealed AUROC, AUPRC and Brier score from terminal-edge probabilities fitted on dev (train + val).

    AUROC and AUPRC are macro one-vs-rest over all decisions, binary tasks included; {} for fewer than
    two decisions.
    """
    if len(decisions) < 2:
        return {}
    import numpy as np
    from sklearn.metrics import average_precision_score

    probabilities, n_edges = edge_purity_probabilities(graph, dev, sealed, decisions)
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray([case.label for case in sealed])
    auprc = []
    one_hot = np.zeros_like(probabilities)
    for index, decision in enumerate(decisions):
        target = (labels == decision).astype(int)
        one_hot[:, index] = target
        if 0 < target.sum() < len(target):
            auprc.append(float(average_precision_score(target, probabilities[:, index])))
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    return {"sealed_auroc": round(macro_ovr_auroc(labels, probabilities, decisions), 4),
            "sealed_auprc": round(float(np.mean(auprc)), 4) if auprc else None,
            "sealed_brier": round(brier, 4),
            "sealed_n_edges": n_edges,
            "proba_source": "terminal_edge_purity_on_dev",
            "auroc_average": "macro_ovr"}
