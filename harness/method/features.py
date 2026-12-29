"""Created features: structured definitions (arithmetic, stream aggregation, external values) and their registry."""
from __future__ import annotations

import ast
import json
import operator
import re
import threading
from dataclasses import dataclass
from pathlib import Path

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}
_UNOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_AGG_OPS = {"exists", "count", "count_distinct", "sum", "mean", "min", "max",
            "last", "delta", "slope", "time_since"}
# exists, count and count_distinct give 0 for an absent stream; the other ops give None (missing)
_EXTERNAL_CACHE = {}
_EXTERNAL_LOCK = threading.Lock()


def _external_values(path: str) -> dict:
    """{case id: value} from a materialization JSON, cached by file mtime."""
    p = Path(path)
    stamp = p.stat().st_mtime_ns
    with _EXTERNAL_LOCK:
        hit = _EXTERNAL_CACHE.get(str(p))
        if hit and hit[0] == stamp:
            return hit[1]
        values = (json.loads(p.read_text()).get("values") or {})
        _EXTERNAL_CACHE[str(p)] = (stamp, values)
        return values


_SLUG_CACHE: dict[str, str] = {}


def _slug(name: str) -> str:
    """Identifier form: "diagnosis: end stage renal disease" -> "diagnosis_end_stage_renal_disease"."""
    hit = _SLUG_CACHE.get(name)
    if hit is None:
        hit = re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z]+", "_", name)).strip("_").lower()
        _SLUG_CACHE[name] = hit
    return hit


def _resolve(ident: str, feats) -> str | None:
    """Feature key that an expr identifier refers to, by exact name or by slug.

    None if there is no such feature or if several features share the slug.
    """
    if ident in feats:
        return ident
    hits = [k for k in feats if _slug(k) == ident]
    return hits[0] if len(hits) == 1 else None


def _eval_expr(node, feats):
    """Arithmetic over feature names; None if a feature is missing or a divisor is 0."""
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body, feats)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        key = _resolve(node.id, feats)
        v = feats.get(key) if key is not None else None
        return None if v is None else float(v)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        a, b = _eval_expr(node.left, feats), _eval_expr(node.right, feats)
        if a is None or b is None:
            return None
        try:
            return _BINOPS[type(node.op)](a, b)
        except ZeroDivisionError:
            return None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        a = _eval_expr(node.operand, feats)
        return None if a is None else _UNOPS[type(node.op)](a)
    raise ValueError("unsupported expression")


def _slope_per_day(pts):
    xs = [-hb for hb, _ in pts]            # hours increasing toward t0
    ys = [v for _, v in pts]
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0
    return (sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / var) * 24.0


@dataclass
class FeatureSpec:
    name: str
    kind: str                              # 'expr' | 'agg' | 'external'
    hypothesis: str = ""
    explanation: str = ""
    expr: str = ""                         # kind == expr
    op: str = ""                           # kind == agg
    stream: str = ""
    window_h: float = 0.0                  # 0 = whole history
    source: str = "created"
    # kind == external
    materialization_path: str = ""
    value_kind: str = "categorical"        # categorical | numeric
    categories: tuple = ()
    aggregation: str = ""
    model_name: str = ""
    system_prompt: str = ""
    prompt_template: str = ""
    question: str = ""

    def valid(self) -> bool:
        if self.kind == "external":
            shape_ok = self.value_kind == "numeric" or bool(self.categories)
            return bool(self.materialization_path and self.question and shape_ok)
        if self.kind == "expr":
            try:
                ast.parse(self.expr, mode="eval")
                return bool(self.expr)
            except Exception:
                return False
        return self.kind == "agg" and self.op in _AGG_OPS and bool(self.stream)

    def evaluate(self, case):
        """Scalar for one case from case.features and case.history; None if unknown."""
        if self.kind == "expr":
            try:
                return _eval_expr(ast.parse(self.expr, mode="eval"), case.features)
            except Exception:
                return None
        if self.kind == "external":
            try:
                return _external_values(self.materialization_path).get(str(case.id))
            except Exception:
                return None
        pts = (getattr(case, "history", None) or {}).get(self.stream) or []
        if self.window_h and self.window_h > 0:
            pts = [(hb, v) for hb, v in pts if hb <= self.window_h]
        op = self.op
        if op == "exists":
            return 1.0 if pts else 0.0
        if op == "count":
            return float(len(pts))
        if op == "count_distinct":
            return float(len({v for _, v in pts}))
        if not pts:
            return None
        vals = [v for _, v in pts]
        if op == "sum":
            return float(sum(vals))
        if op == "mean":
            return sum(vals) / len(vals)
        if op == "min":
            return min(vals)
        if op == "max":
            return max(vals)
        if op == "last":
            return pts[-1][1]              # time-ascending
        if op == "delta":
            return (vals[-1] - vals[-2]) if len(vals) >= 2 else None
        if op == "time_since":
            return min(hb for hb, _ in pts)    # hours since the most recent event
        if op == "slope":
            return _slope_per_day(pts) if len(pts) >= 2 else None
        return None

    def describe(self) -> str:
        if self.kind == "external":
            return f"{self.name} := {self.source}[{self.question}] ({self.aggregation})"
        if self.kind == "expr":
            return f"{self.name} := {self.expr}"
        w = f", {self.window_h:g}h" if self.window_h else ""
        return f"{self.name} := {self.op}({self.stream}{w})"

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "hypothesis": self.hypothesis,
                "explanation": self.explanation, "expr": self.expr, "op": self.op,
                "stream": self.stream, "window_h": self.window_h, "source": self.source,
                "materialization_path": self.materialization_path,
                "value_kind": self.value_kind, "categories": list(self.categories),
                "aggregation": self.aggregation,
                "model_name": self.model_name, "system_prompt": self.system_prompt,
                "prompt_template": self.prompt_template, "question": self.question}

    def definition_key(self) -> tuple:
        """Fields that determine the value; hypothesis, explanation and source are left out."""
        if self.kind == "expr":
            return (self.kind, self.expr)
        if self.kind == "external":
            return (self.kind, self.materialization_path, self.value_kind,
                    tuple(self.categories), self.aggregation,
                    self.model_name, self.system_prompt, self.prompt_template, self.question)
        return (self.kind, self.op, self.stream, float(self.window_h or 0.0))


class FeatureRegistry:
    """Created features of one run: every definition (archive) and the active ones (specs)."""

    def __init__(self) -> None:
        self.archive: dict[str, FeatureSpec] = {}  # every definition seen in the run
        self.specs: dict[str, FeatureSpec] = {}    # active definitions

    def names(self) -> list[str]:
        return list(self.specs)

    def add(self, spec: FeatureSpec) -> FeatureSpec:
        """Activate spec and return the archived definition; ValueError if the name has another definition."""
        prior = self.archive.get(spec.name)
        if prior is not None and prior.definition_key() != spec.definition_key():
            raise ValueError(f"FeatureSpec name collision for {spec.name!r}")
        canonical = prior or spec
        self.archive.setdefault(spec.name, canonical)
        self.specs[spec.name] = canonical
        return canonical

    def remove(self, name: str) -> None:
        """Deactivate; the definition stays in the archive."""
        self.specs.pop(name, None)

    def restore_archive(self, raw: dict) -> None:
        """Load serialized definitions into the archive without activating them."""
        for name, value in (raw or {}).items():
            data = dict(value)
            data.setdefault("name", name)
            spec = FeatureSpec(**{
                key: val for key, val in data.items()
                if key in FeatureSpec.__dataclass_fields__
            })
            prior = self.archive.get(spec.name)
            if prior is not None and prior.definition_key() != spec.definition_key():
                raise ValueError(f"FeatureSpec name collision for {spec.name!r}")
            self.archive.setdefault(spec.name, spec)

    def activate(self, name: str) -> FeatureSpec:
        spec = self.archive[name]
        self.specs[name] = spec
        return spec

    def _reads(self, spec: FeatureSpec) -> set[str]:
        """Names of the active specs that this spec's expr reads."""
        out = set()
        for ident in _expr_dependencies(spec):
            hit = _resolve(ident, self.specs)
            if hit is not None and hit != spec.name:
                out.add(hit)
        return out

    def ordered(self) -> list[FeatureSpec]:
        """Active specs in dependency order, ties by insertion order; a cycle and its dependents come last."""
        reads = {n: self._reads(s) for n, s in self.specs.items()}
        remaining = list(self.specs)
        done, out = set(), []
        while remaining:
            ready = [n for n in remaining if reads[n] <= done]
            if not ready:                                       # cycle
                out.extend(self.specs[n] for n in remaining)
                break
            for n in ready:
                out.append(self.specs[n]); done.add(n)
            remaining = [n for n in remaining if n not in done]
        return out

    def dependents(self, name: str) -> list[FeatureSpec]:
        """Active specs that read `name` directly or indirectly, in dependency order."""
        reads = {n: self._reads(s) for n, s in self.specs.items()}
        hit = {name}
        grown = True
        while grown:
            grown = False
            for n, r in reads.items():
                if n not in hit and r & hit:
                    hit.add(n); grown = True
        hit.discard(name)
        return [s for s in self.ordered() if s.name in hit]

    def inject(self, cases) -> None:
        """Compute every active feature into case.features."""
        for spec in self.ordered():
            for c in cases:
                c.features[spec.name] = spec.evaluate(c)

    def inject_one(self, spec, *case_lists) -> None:
        """Compute one feature and every feature that reads it."""
        for s in [spec] + self.dependents(spec.name):
            for cases in case_lists:
                for c in cases:
                    c.features[s.name] = s.evaluate(c)

    def drop(self, name, *case_lists) -> None:
        """Deactivate a feature and remove its values from the cases; the definition stays in the archive."""
        self.specs.pop(name, None)
        for cases in case_lists:
            for c in cases:
                c.features.pop(name, None)

    def uses(self, name: str, graph) -> bool:
        """True if the graph needs this feature, directly or through another feature."""
        return name in referenced_spec_names(graph, self.archive)


def _expr_dependencies(spec: FeatureSpec) -> set[str]:
    if spec.kind != "expr" or not spec.expr:
        return set()
    try:
        tree = ast.parse(spec.expr, mode="eval")
    except (SyntaxError, ValueError):
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def referenced_spec_names(graph, archive: dict[str, FeatureSpec]) -> set[str]:
    """Archived features a graph needs, including those their exprs read."""
    wanted = set(graph.feature_refs()) & set(archive)
    pending = list(wanted)
    while pending:
        name = pending.pop()
        for ident in _expr_dependencies(archive[name]):
            dependency = _resolve(ident, archive)
            if dependency is not None and dependency not in wanted:
                wanted.add(dependency)
                pending.append(dependency)
    return wanted


def serialized_spec_closure(graph, archive: dict[str, FeatureSpec]) -> dict[str, dict]:
    wanted = referenced_spec_names(graph, archive)
    return {name: spec.to_dict() for name, spec in archive.items() if name in wanted}


def missing_graph_features(graph, archive: dict[str, FeatureSpec], base_features) -> set[str]:
    """Graph references found in neither the base features nor the archive."""
    return set(graph.feature_refs()) - set(base_features) - set(archive)
