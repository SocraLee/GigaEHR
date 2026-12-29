"""Structured edits of a decision graph.

`apply` returns a new graph and leaves the input unchanged; None means the edit does not apply.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from harness.engine.ir import Branch, DecisionGraph, Node, normalize_concept


def _ensure_decision(g: DecisionGraph, label: str) -> str:
    for nid, n in g.nodes.items():
        if n.kind == "decision" and n.decision == label and not n.tentative:
            return nid
    nid = f"d_{re.sub(r'[^A-Za-z0-9]+', '_', label).lower()}"
    g.nodes[nid] = Node(id=nid, kind="decision", decision=label)
    return nid


def _ensure_tentative(g: DecisionGraph, lean: str) -> str:
    """Id of the tentative decision node for label `lean`, created if absent."""
    for nid, n in g.nodes.items():
        if n.kind == "decision" and n.decision == lean and n.tentative:
            return nid
    nid = f"lean_{re.sub(r'[^A-Za-z0-9]+', '_', lean).lower()}"
    while nid in g.nodes:
        nid += "_"
    g.nodes[nid] = Node(id=nid, kind="decision", decision=lean, tentative=True)
    return nid


def _resolve(g: DecisionGraph, target: str) -> str:
    """Node id for a target given as a node id or a decision label; the decision node is created if absent."""
    return target if target in g.nodes else _ensure_decision(g, target)


def _splice(g: DecisionGraph, on_node, on_branch):
    """(fallthrough, attach): current target of the edge, and a function pointing the edge at a new node id.

    on_node=None selects the graph entry.
    """
    if on_node is None:
        old_entry = g.entry

        def attach(nid):
            g.entry = nid
        return old_entry, attach
    node = g.nodes[on_node]
    if on_branch == "missing":
        orig = node.missing_to

        def attach(nid):
            node.missing_to = nid
    else:
        idx = int(on_branch)
        orig = node.branches[idx].to

        def attach(nid):
            node.branches[idx].to = nid
    return orig, attach


def _fresh_id(g: DecisionGraph, prefix: str) -> str:
    i = 0
    while f"{prefix}{i}" in g.nodes:
        i += 1
    return f"{prefix}{i}"


def _fmt_val(v: Any) -> str:
    """Text of a branch value for describe(); "" for None."""
    if v is None:
        return ""
    if isinstance(v, dict) and "attr" in v:
        return f" [attr:{v['attr']}]"
    return f" {v}"


def _mk_branch(op: str, to: str, value: Any) -> Branch:
    """Test branch; value {"attr": name} compares with another feature instead of a constant."""
    if isinstance(value, dict) and "attr" in value:
        return Branch(op, to, value=None, value_attr=str(value["attr"]))
    return Branch(op, to, value)


class Edit:
    """Base class of all edits."""
    kind = "edit"             # subclasses: "structural" | "scalar" | "metadata"

    def apply(self, graph: DecisionGraph) -> DecisionGraph:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover
        raise NotImplementedError

    def signature(self) -> str:
        return self.describe()


@dataclass
class InsertOverride(Edit):
    """Chain of tests, one per condition: a case that meets all of them gets `decision`.

    A failed or missing condition follows the previous route.
    """
    conds: list               # [(attr, op, value), ...]; value None for truthy
    decision: str
    concept: Any = None       # stored on the first test of the chain
    on_node: Any = None       # None = insert before the entry node
    on_branch: Any = None     # branch index or "missing"
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        target = _ensure_decision(g, self.decision)
        old_entry, attach = _splice(g, self.on_node, self.on_branch)
        prev = target
        pref = "ov" if len(self.conds) == 1 else "co"
        for attr, op, value in reversed(self.conds):
            nid = _fresh_id(g, pref)
            g.nodes[nid] = Node(nid, "test", attr=attr,
                                branches=[_mk_branch(op, prev, value), Branch("else", old_entry)],
                                missing_to=old_entry)
            prev = nid
        if prev in g.nodes and g.nodes[prev].kind != "decision":
            g.nodes[prev].concept = normalize_concept(self.concept)
        attach(prev)
        return g

    def describe(self):
        parts = " AND ".join(f"{a} {o}{_fmt_val(v)}" for a, o, v in self.conds)
        return f"InsertOverride({parts} → {self.decision})"


@dataclass
class InsertScoreOverride(Edit):
    """Linear score node: bias + sum(weight * feature) >= 0 gives `decision`, else the previous route."""
    terms: list               # [(feature, weight), ...]
    bias: float
    decision: str
    concept: Any = None
    on_node: Any = None       # None = insert before the entry node
    on_branch: Any = None     # branch index or "missing"
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        target = _ensure_decision(g, self.decision)
        old_entry, attach = _splice(g, self.on_node, self.on_branch)
        nid = _fresh_id(g, "sc")
        g.nodes[nid] = Node(nid, "score", terms=[tuple(t) for t in self.terms], bias=float(self.bias),
                            branches=[Branch("ge", target, 0.0), Branch("else", old_entry)],
                            missing_to=old_entry, concept=normalize_concept(self.concept))
        attach(nid)
        return g

    def describe(self):
        body = " ".join(f"{w:+.3g}·{f}" for f, w in self.terms)
        return f"InsertScoreOverride(score={self.bias:+.3g} {body} ≥0 → {self.decision})"


@dataclass
class InsertTest(Edit):
    """Test on an existing edge: a match gives `decision`, else and missing keep the previous target."""
    on_node: str
    on_branch: Any            # branch index or "missing"
    attr: str
    op: str
    value: Any
    decision: str
    concept: Any = None
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        node = g.nodes[self.on_node]
        orig = node.missing_to if self.on_branch == "missing" else node.branches[self.on_branch].to
        target = _ensure_decision(g, self.decision)
        nid = _fresh_id(g, "it")
        g.nodes[nid] = Node(nid, "test", attr=self.attr,
                            branches=[_mk_branch(self.op, target, self.value), Branch("else", orig)],
                            missing_to=orig, concept=normalize_concept(self.concept))
        if self.on_branch == "missing":
            node.missing_to = nid
        else:
            node.branches[self.on_branch].to = nid
        return g

    def describe(self):
        return (f"InsertTest({self.on_node}[{self.on_branch}]: "
                f"{self.attr} {self.op}{_fmt_val(self.value)} → {self.decision})")


@dataclass
class InsertRouter(Edit):
    """Multi-way split on one feature.

    numeric: band i is [cuts[i-1], cuts[i]) and goes to targets[i].
    categorical: a value equal to cuts[i] goes to targets[i], any other value to the last target.
    """
    attr: str
    cuts: list                 # strictly ascending cut points, or category values
    targets: list              # len(cuts) + 1 decision labels or node ids
    mode: str = "numeric"      # 'numeric' | 'categorical'
    on_node: Any = None        # None = insert before the entry node
    on_branch: Any = None      # branch index or "missing"
    missing_to: Any = None     # default: the last target
    concept: Any = None
    kind = "structural"

    def apply(self, graph):
        if len(self.targets) != len(self.cuts) + 1 or len(self.cuts) < 1:
            return None
        if self.mode == "numeric":
            cs = [float(c) for c in self.cuts]
            if cs != sorted(cs) or len(set(cs)) != len(cs):
                return None
        g = graph.copy()
        tgt = [_resolve(g, str(t)) for t in self.targets]
        if self.mode == "numeric":
            brs = [Branch("lt", tgt[i], float(c)) for i, c in enumerate(self.cuts)]
        else:
            brs = [Branch("eq", tgt[i], self.cuts[i]) for i in range(len(self.cuts))]
        brs.append(Branch("else", tgt[-1]))
        mt = _resolve(g, str(self.missing_to)) if self.missing_to is not None else tgt[-1]
        nid = _fresh_id(g, "rt")
        g.nodes[nid] = Node(nid, "test", attr=self.attr, branches=brs, missing_to=mt,
                            concept=normalize_concept(self.concept))
        if self.on_node is None:
            g.entry = nid
        else:
            node = g.nodes.get(self.on_node)
            if node is None:
                return None
            if self.on_branch == "missing":
                node.missing_to = nid
            else:
                node.branches[int(self.on_branch)].to = nid
        return g

    def describe(self):
        bands = []
        if self.mode == "numeric":
            lo = "-∞"
            for c, t in zip(self.cuts, self.targets):
                bands.append(f"[{lo},{c})→{t}"); lo = c
            bands.append(f"[{lo},∞)→{self.targets[-1]}")
        else:
            for v, t in zip(self.cuts, self.targets):
                bands.append(f"={v}→{t}")
            bands.append(f"else→{self.targets[-1]}")
        return f"InsertRouter({self.attr}: {' | '.join(bands)})"


@dataclass
class InsertTree(Edit):
    """Fitted tree expanded into test nodes on an edge.

    tree: nested {"feature", "threshold", "left", "right"}, left = value <= threshold; leaves are
    {"divert": bool}, True gives `decision`, False and missing values keep the previous target.
    """
    tree: dict
    decision: str
    on_node: Any = None       # None = insert before the entry node
    on_branch: Any = None     # branch index or "missing"
    concept: Any = None
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        target = _ensure_decision(g, self.decision)
        fallthrough, attach = _splice(g, self.on_node, self.on_branch)

        def build(node):
            if "divert" in node:
                return target if node["divert"] else fallthrough
            left, right = build(node["left"]), build(node["right"])
            nid = _fresh_id(g, "tr")
            g.nodes[nid] = Node(nid, "test", attr=node["feature"],
                                branches=[Branch("le", left, float(node["threshold"])),
                                          Branch("else", right)],
                                missing_to=fallthrough)
            return nid

        root = build(self.tree)
        if root in g.nodes and g.nodes[root].kind != "decision":
            g.nodes[root].concept = normalize_concept(self.concept)
        attach(root)
        return g

    def describe(self):
        def depth(n):
            return 0 if "divert" in n else 1 + max(depth(n["left"]), depth(n["right"]))

        def leaves(n):
            return 1 if "divert" in n else leaves(n["left"]) + leaves(n["right"])
        return (f"InsertTree(depth {depth(self.tree)}, {leaves(self.tree)} leaves "
                f"→ {self.decision} on {self.on_node}[{self.on_branch}])")


@dataclass
class SetThreshold(Edit):
    """Change the comparison value of one branch."""
    node_id: str
    branch_index: int
    value: Any
    kind = "scalar"

    def apply(self, graph):
        g = graph.copy()
        g.nodes[self.node_id].branches[self.branch_index].value = self.value
        return g

    def describe(self):
        return f"SetThreshold({self.node_id}[{self.branch_index}] = {self.value})"


@dataclass
class Redirect(Edit):
    """Point one branch at another node id or decision label."""
    node_id: str
    branch_index: int
    to: str
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        g.nodes[self.node_id].branches[self.branch_index].to = _resolve(g, self.to)
        return g

    def describe(self):
        return f"Redirect({self.node_id}[{self.branch_index}] → {self.to})"


@dataclass
class SetMissingRoute(Edit):
    """Change where a node routes missing values."""
    node_id: str
    to: str
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        g.nodes[self.node_id].missing_to = _resolve(g, self.to)
        return g

    def describe(self):
        return f"SetMissingRoute({self.node_id} → {self.to})"


@dataclass
class DeleteNode(Edit):
    """Remove a node; its incoming edges go to `redirect_to`."""
    node_id: str
    redirect_to: str
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        to = _resolve(g, self.redirect_to)
        if g.entry == self.node_id:
            g.entry = to
        for n in g.nodes.values():
            if n.kind not in ("test", "score", "scorecard"):
                continue
            for b in n.branches:
                if b.to == self.node_id:
                    b.to = to
            if n.missing_to == self.node_id:
                n.missing_to = to
        g.nodes.pop(self.node_id, None)
        return g

    def describe(self):
        return f"DeleteNode({self.node_id} → {self.redirect_to})"


@dataclass
class DeferForInfo(Edit):
    """Test on an edge that sends matching cases to a tentative "lean" decision.

    Tentative decisions are scored as the class `lean`; the Validator accepts them only when allow_abstain is on.
    """
    on_node: str
    on_branch: Any            # branch index or "missing"
    attr: str
    op: str
    value: Any
    lean: str                 # decision label
    needs: str                # information needed, required; stored as the edge note
    concept: Any = None
    kind = "structural"

    def apply(self, graph):
        if not (self.needs or "").strip() or not (self.lean or "").strip():
            return None
        g = graph.copy()
        node = g.nodes[self.on_node]
        orig = node.missing_to if self.on_branch == "missing" else node.branches[self.on_branch].to
        target = _ensure_tentative(g, self.lean)
        nid = _fresh_id(g, "ask")
        match = _mk_branch(self.op, target, self.value)
        match.note = self.needs.strip()
        g.nodes[nid] = Node(nid, "test", attr=self.attr,
                            branches=[match, Branch("else", orig)], missing_to=orig,
                            concept=normalize_concept(self.concept))
        if self.on_branch == "missing":
            node.missing_to = nid
        else:
            node.branches[self.on_branch].to = nid
        return g

    def describe(self):
        return (f"DeferForInfo({self.on_node}[{self.on_branch}]: {self.attr} {self.op}"
                f"{_fmt_val(self.value)} → lean {self.lean} [needs: {self.needs[:40]}])")


# metadata edits: no effect on predictions
@dataclass
class UpdateConcept(Edit):
    node_id: str
    concept: Any = None       # {name, intent}; None removes it
    kind = "metadata"

    def apply(self, graph):
        g = graph.copy()
        node = g.nodes.get(self.node_id)
        if node is None or node.kind == "decision":
            return None
        normalized = normalize_concept(self.concept)
        if self.concept is not None and normalized is None:
            return None
        if node.concept is None and normalized is not None:
            return None                 # only an existing concept can be changed
        node.concept = normalized
        return g

    def describe(self):
        concept = normalize_concept(self.concept)
        return (f"UpdateConcept({self.node_id} → {concept['name']})" if concept
                else f"UpdateConcept({self.node_id} → clear)")


@dataclass
class UpdateTopologyIdea(Edit):
    idea: str
    kind = "metadata"

    def apply(self, graph):
        g = graph.copy()
        g.topology_idea = " ".join(str(self.idea or "").split())[:1200] or None
        return g

    def describe(self):
        return f"UpdateTopologyIdea({(self.idea or '')[:60]})"


def _repoint(g: DecisionGraph, frm: str, to: str) -> None:
    """Send all edges into `frm`, and the entry, to `to`."""
    if g.entry == frm:
        g.entry = to
    for n in g.nodes.values():
        for b in n.branches:
            if b.to == frm:
                b.to = to
        if n.missing_to == frm:
            n.missing_to = to


def _out_targets(n: Node) -> list[str]:
    return [b.to for b in n.branches] + ([n.missing_to] if n.missing_to else [])


@dataclass
class CollapseNode(Edit):
    """Remove a node whose outgoing edges all lead to the same target; None otherwise."""
    node_id: str
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        n = g.nodes.get(self.node_id)
        if n is None or n.kind not in ("test", "score", "scorecard"):
            return None
        tgts = set(_out_targets(n))
        if len(tgts) != 1:
            return None
        to = tgts.pop()
        if to == self.node_id:
            return None
        _repoint(g, self.node_id, to)
        g.nodes.pop(self.node_id, None)
        return g

    def describe(self):
        return f"CollapseNode({self.node_id})"


@dataclass
class MergeNodes(Edit):
    """Merge `drop_id` into `keep_id` when both have the same content and targets; None otherwise."""
    keep_id: str
    drop_id: str
    kind = "structural"

    @staticmethod
    def _sig(n: Node):
        return (n.kind, n.attr, n.missing_to, n.decision,
                tuple((b.op, repr(b.value), b.value_attr, b.to) for b in n.branches),
                repr(n.bins), repr(n.terms), n.bias)

    def apply(self, graph):
        g = graph.copy()
        a, b = g.nodes.get(self.keep_id), g.nodes.get(self.drop_id)
        if a is None or b is None or self.keep_id == self.drop_id:
            return None
        if self._sig(a) != self._sig(b):
            return None
        _repoint(g, self.drop_id, self.keep_id)
        g.nodes.pop(self.drop_id, None)
        return g

    def describe(self):
        return f"MergeNodes(keep {self.keep_id}, drop {self.drop_id})"


@dataclass
class ReorderConjunction(Edit):
    """Reorder the conditions of an AND chain (as built by InsertOverride); node ids stay in place.

    None if `head_id` does not start a chain of two or more tests or `order` is not a permutation.
    """
    head_id: str
    order: list               # new order of the chain positions, 0-based
    kind = "structural"

    def _chain(self, g: DecisionGraph):
        """Node ids of the chain from the head, or None."""
        ids, cur, fallthrough = [], self.head_id, None
        seen = set()
        while cur in g.nodes and cur not in seen:
            n = g.nodes[cur]
            seen.add(cur)
            if n.kind != "test" or len(n.branches) != 2:
                break
            match, els = n.branches[0], n.branches[1]
            if match.op == "else" or els.op != "else":
                break
            f = els.to
            if n.missing_to != f:             # else and missing must have the same target
                break
            if fallthrough is None:
                fallthrough = f
            elif f != fallthrough:
                break
            ids.append(cur)
            nxt = match.to
            if nxt in g.nodes and g.nodes[nxt].kind == "test" and nxt not in seen:
                cur = nxt
            else:
                break
        return ids or None

    def apply(self, graph):
        g = graph.copy()
        ids = self._chain(g)
        if not ids or len(ids) < 2:
            return None
        if sorted(self.order) != list(range(len(ids))):
            return None
        preds = [(g.nodes[i].attr, g.nodes[i].branches[0].op,
                  g.nodes[i].branches[0].value, g.nodes[i].branches[0].value_attr) for i in ids]
        for pos, i in enumerate(ids):
            attr, op, val, vattr = preds[self.order[pos]]
            nb = g.nodes[i].branches[0]
            g.nodes[i].attr, nb.op, nb.value, nb.value_attr = attr, op, val, vattr
        return g

    def describe(self):
        return f"ReorderConjunction({self.head_id}: {self.order})"


@dataclass
class InsertScoreCard(Edit):
    """Points score: total points >= cutoff gives `decision`, else the previous route.

    A bin gives the points of the bucket its feature falls in, 0 if the feature is missing.
    """
    bins: list                # [{feature, splits (ascending), points (len(splits) + 1), rationale, direction}]
    cutoff: float
    decision: str
    concept: Any = None
    on_node: Any = None       # None = insert before the entry node
    on_branch: Any = None     # branch index or "missing"
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        target = _ensure_decision(g, self.decision)
        old_entry, attach = _splice(g, self.on_node, self.on_branch)
        nid = _fresh_id(g, "card")
        g.nodes[nid] = Node(nid, "scorecard",
                            bins=[{"feature": b["feature"], "splits": list(b.get("splits", [])),
                                   "points": list(b.get("points", [0])), "rationale": b.get("rationale", ""),
                                   "direction": int(b.get("direction", 0) or 0)}
                                  for b in self.bins],
                            branches=[Branch("ge", target, float(self.cutoff)), Branch("else", old_entry)],
                            missing_to=old_entry, concept=normalize_concept(self.concept))
        attach(nid)
        return g

    def describe(self):
        items = " + ".join(f"{b['feature']}{b.get('points')}" for b in self.bins)
        return f"InsertScoreCard([{items}] ≥ {self.cutoff} → {self.decision})"


@dataclass
class AddBin(Edit):
    """Add one bin to a scorecard node."""
    node_id: str
    feature: str
    splits: list
    points: list
    rationale: str = ""
    direction: int = 0        # +1 / -1: points must not decrease / increase; 0 = free
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        g.nodes[self.node_id].bins.append(
            {"feature": self.feature, "splits": list(self.splits),
             "points": list(self.points), "rationale": self.rationale,
             "direction": int(self.direction or 0)})
        return g

    def describe(self):
        d = {1: " ↑", -1: " ↓"}.get(self.direction, "")
        return f"AddBin({self.node_id}: {self.feature} splits={self.splits} pts={self.points}{d})"


@dataclass
class RemoveBin(Edit):
    """Remove one bin from a scorecard node; an index out of range changes nothing."""
    node_id: str
    bin_index: int
    kind = "structural"

    def apply(self, graph):
        g = graph.copy()
        bins = g.nodes[self.node_id].bins
        if 0 <= self.bin_index < len(bins):
            bins.pop(self.bin_index)
        return g

    def describe(self):
        return f"RemoveBin({self.node_id}[{self.bin_index}])"


@dataclass
class EditBin(Edit):
    """Change the splits, points or direction of one bin; None = unchanged."""
    node_id: str
    bin_index: int
    splits: Any = None
    points: Any = None
    direction: Any = None
    kind = "scalar"

    def apply(self, graph):
        g = graph.copy()
        b = g.nodes[self.node_id].bins[self.bin_index]
        if self.splits is not None:
            b["splits"] = list(self.splits)
        if self.points is not None:
            b["points"] = list(self.points)
        if self.direction is not None:
            b["direction"] = int(self.direction)
        return g

    def describe(self):
        return f"EditBin({self.node_id}[{self.bin_index}] splits={self.splits} pts={self.points})"


@dataclass
class SetCutoff(Edit):
    """Change the cutoff of a scorecard."""
    node_id: str
    value: float
    kind = "scalar"

    def apply(self, graph):
        g = graph.copy()
        for b in g.nodes[self.node_id].branches:
            if b.op == "ge":
                b.value = float(self.value)
                break
        return g

    def describe(self):
        return f"SetCutoff({self.node_id} = {self.value})"


