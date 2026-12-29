"""Decision graph: a DAG of test, score, scorecard and decision nodes."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

_MISSING = object()
_UNSET = object()
MAX_CONCEPT_NODES = 8


def normalize_concept(value: Any) -> Optional[dict[str, str]]:
    """{"name", "intent"} cut to 80 and 280 characters, or None if either is empty."""
    if not isinstance(value, dict):
        return None
    name = " ".join(str(value.get("name", "")).split())
    intent = " ".join(str(value.get("intent", "")).split())
    if not name or not intent:
        return None
    return {"name": name[:80], "intent": intent[:280]}

# Entry of the decision set that allows tentative decision nodes; never a node label.
# A tentative node carries a real label and is scored as that class.
TENTATIVE_GATE = "__tentative__"


@dataclass
class Branch:
    """Conditional edge out of a node."""
    op: str                       # lt | le | gt | ge | eq | truthy | between | else
    to: str
    value: Any = None             # number; [lo, hi] inclusive for 'between'; literal for 'eq'
    value_attr: Optional[str] = None  # compare with this feature instead of `value`; lt/le/gt/ge/eq only
    note: Optional[str] = None    # information needed; required on edges to a tentative node

    def matches(self, v: Any, target: Any = _UNSET) -> bool:
        if self.op == "else":
            return True
        if self.op == "truthy":
            return bool(v)
        t = self.value if target is _UNSET else target
        if self.op == "eq":
            return v == t
        if self.op == "lt":
            return v < t
        if self.op == "le":
            return v <= t
        if self.op == "gt":
            return v > t
        if self.op == "ge":
            return v >= t
        if self.op == "between":
            lo, hi = t
            return lo <= v <= hi
        raise ValueError(f"unknown branch op: {self.op!r}")


@dataclass
class Node:
    id: str
    kind: str                                     # 'test' | 'decision' | 'score' | 'scorecard'
    attr: Optional[str] = None                    # test: feature name
    branches: list[Branch] = field(default_factory=list)
    missing_to: Optional[str] = None              # test/score: next node when an input is missing
    decision: Optional[str] = None                # decision: label
    tentative: bool = False                       # decision: low-confidence leaf
    terms: list = field(default_factory=list)     # score: [(feature, weight), ...]
    bias: float = 0.0                             # score: intercept
    bins: list = field(default_factory=list)      # scorecard: [{feature, splits, points, rationale, direction}]
    concept: Optional[dict[str, str]] = None      # {name, intent}


@dataclass
class DecisionGraph:
    entry: str
    nodes: dict[str, Node]
    topology_idea: Optional[str] = None            # free-text design note

    def copy(self) -> "DecisionGraph":
        return copy.deepcopy(self)

    def successors(self, nid: str):
        """Yield the ids this node can route to, missing route included."""
        node = self.nodes[nid]
        for b in node.branches:
            if b.to:
                yield b.to
        if node.missing_to:
            yield node.missing_to

    def feature_refs(self) -> set[str]:
        """Names of all features the graph reads."""
        refs: set[str] = set()
        for node in self.nodes.values():
            if node.kind == "test" and node.attr:
                refs.add(node.attr)
            elif node.kind == "score":
                refs.update(str(feature) for feature, _ in node.terms if feature)
            elif node.kind == "scorecard":
                refs.update(str(item["feature"]) for item in node.bins if item.get("feature"))
            refs.update(str(branch.value_attr) for branch in node.branches if branch.value_attr)
        return refs

    def decide(self, features: dict[str, Any]) -> tuple[str, list[str]]:
        """(decision, visited node ids); raises on a malformed graph.

        Missing inputs are not imputed: test and score nodes follow missing_to, a scorecard
        bin adds 0 points.
        """
        path: list[str] = []
        cur = self.entry
        for _ in range(len(self.nodes) + 1):
            node = self.nodes[cur]
            path.append(cur)
            if node.kind == "decision":
                return node.decision, path
            if node.kind == "score":
                s, miss = node.bias, False
                for f, w in node.terms:
                    fv = features.get(f, _MISSING)
                    if fv is _MISSING or fv is None:
                        miss = True
                        break
                    s += w * float(fv)
                if miss:
                    if node.missing_to is None:
                        raise RuntimeError(f"node {cur!r}: missing score input, no missing_to")
                    cur = node.missing_to
                    continue
                nxt = next((b.to for b in node.branches if b.matches(s)), None)
                if nxt is None:
                    raise RuntimeError(f"node {cur!r}: no branch matched score {s!r}")
                cur = nxt
                continue
            if node.kind == "scorecard":
                total = 0.0
                for b in node.bins:
                    fv = features.get(b.get("feature"), _MISSING)
                    if fv is _MISSING or fv is None:
                        continue
                    splits, pts = b.get("splits", []), b.get("points", [0])
                    idx = sum(1 for s in splits if float(fv) >= s)   # buckets are [split_i, split_i+1)
                    total += pts[idx] if idx < len(pts) else (pts[-1] if pts else 0.0)
                nxt = next((br.to for br in node.branches if br.matches(total)), None)
                if nxt is None:
                    raise RuntimeError(f"node {cur!r}: no branch matched scorecard total {total!r}")
                cur = nxt
                continue
            v = features.get(node.attr, _MISSING)
            if v is _MISSING or v is None:
                if node.missing_to is None:
                    raise RuntimeError(f"node {cur!r}: missing '{node.attr}' and no missing_to")
                cur = node.missing_to
                continue
            nxt, go_missing = None, False
            for b in node.branches:
                if b.value_attr is not None:
                    rv = features.get(b.value_attr, _MISSING)
                    if rv is _MISSING or rv is None:
                        go_missing = True
                        break
                    if b.matches(v, float(rv)):
                        nxt = b.to
                        break
                elif b.matches(v):
                    nxt = b.to
                    break
            if go_missing:
                if node.missing_to is None:
                    raise RuntimeError(f"node {cur!r}: missing baseline attr and no missing_to")
                cur = node.missing_to
                continue
            if nxt is None:
                raise RuntimeError(f"node {cur!r}: no branch matched {v!r}")
            cur = nxt
        raise RuntimeError("cycle detected in DecisionGraph")

    def to_dict(self) -> dict:
        out = {
            "entry": self.entry,
            "nodes": {
                nid: {
                    "kind": n.kind, "attr": n.attr, "decision": n.decision,
                    **({"concept": normalize_concept(n.concept)} if normalize_concept(n.concept) else {}),
                    **({"tentative": True} if n.tentative else {}),
                    "missing_to": n.missing_to,
                    "branches": [
                        {"op": b.op, "to": b.to, "value": b.value,
                         **({"value_attr": b.value_attr} if b.value_attr is not None else {}),
                         **({"note": b.note} if b.note is not None else {})}
                        for b in n.branches
                    ],
                    **({"terms": n.terms, "bias": n.bias} if n.kind == "score" else {}),
                    **({"bins": n.bins} if n.kind == "scorecard" else {}),
                }
                for nid, n in self.nodes.items()
            },
        }
        if (self.topology_idea or "").strip():
            out["topology_idea"] = " ".join(self.topology_idea.split())[:1200]
        return out

    @staticmethod
    def from_dict(d: dict) -> "DecisionGraph":
        nodes = {
            nid: Node(
                id=nid, kind=nd["kind"], attr=nd.get("attr"),
                decision=nd.get("decision"), tentative=bool(nd.get("tentative", False)),
                missing_to=nd.get("missing_to"),
                branches=[Branch(b["op"], b["to"], b.get("value"), b.get("value_attr"), b.get("note"))
                          for b in nd.get("branches", [])],
                terms=[tuple(t) for t in nd.get("terms", [])], bias=nd.get("bias", 0.0),
                bins=[dict(b) for b in nd.get("bins", [])],
                concept=normalize_concept(nd.get("concept")),
            )
            for nid, nd in d["nodes"].items()
        }
        idea = " ".join(str(d.get("topology_idea", "")).split())[:1200] or None
        return DecisionGraph(entry=d["entry"], nodes=nodes, topology_idea=idea)
