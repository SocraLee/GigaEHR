"""The delivered System 1 program of one run: the graph as skill text, and a patient's path through it."""
from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

from harness.dataset.loader import read_cases
from harness.engine.ir import DecisionGraph
from harness.system2.record import _fmt

_OPS = {"ge": ">=", "gt": ">", "le": "<=", "lt": "<", "eq": "=="}

_AGG_TEXT = {
    "max": "maximum of", "min": "minimum of", "mean": "mean of", "sum": "sum of", "last": "most recent value of",
    "count": "number of observations of", "count_distinct": "number of distinct values of",
    "exists": "1 if any observation of {s} exists else 0", "delta": "most recent minus previous value of",
    "time_since": "hours since the most recent observation of", "slope": "linear slope per day of",
}


def _slug(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z]+", "_", name)).strip("_").lower()


class DeliveredProgram:
    """Delivered graph of one run, its feature specs and the feature values of every case."""

    def __init__(self, cfg, dataset_dir, run_dir):
        self.cfg = cfg
        self.task = cfg.name
        self.decisions = list(self.cfg.cohort.decisions)
        self.dataset_dir = Path(dataset_dir)
        self.run = Path(run_dir)
        self.graph = DecisionGraph.from_dict(json.loads((self.run / "pi_final.json").read_text()))
        dm = json.loads((self.run / "delivery_materialization.json").read_text())
        self.materialization_id = dm["materialization_id"]
        if self.materialization_id is None:
            raise ValueError(f"{self.run}: guided System 2 needs a System 1 run without slides")
        mdir = self.run / "materializations" / self.materialization_id
        self.manifest = json.loads((mdir / "manifest.json").read_text())
        self.specs = self.manifest.get("feature_specs", {})
        if isinstance(self.specs, list):                     # list of spec dicts
            self.specs = {s["name"]: s for s in self.specs if isinstance(s, dict)}
        self.promoted = list(self.manifest.get("promoted_features", []))
        vp = pl.read_parquet(mdir / "values.parquet")
        self.values = {}
        self.split = {}
        for cid, s, fn, v in vp.iter_rows():
            self.values.setdefault(cid, {})[fn] = v
            self.split[cid] = s
        self.value_names = sorted(vp["feature_name"].unique().to_list())
        self.labels = dict(read_cases(self.dataset_dir).select("case_id", "label").iter_rows())
        self.refs = sorted(self.graph.feature_refs())
        self._unslug = {}
        for n in list(self.specs) + self.value_names + self.promoted:
            self._unslug.setdefault(_slug(n), n)
        self.purity = self._edge_purity()

    def _needed_specs(self) -> list[str]:
        """Specs the graph reads and the specs their exprs depend on, in dependency order."""
        order, seen = [], set()

        def visit(n):
            if n in seen or n not in self.specs:
                return
            seen.add(n)
            s = self.specs[n]
            if s.get("kind") == "expr":
                for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s.get("expr", "")):
                    visit(self._unslug.get(ident, ident))
            order.append(n)

        for r in self.refs:
            visit(r)
        return order

    def _readable_expr(self, expr: str) -> str:
        return re.sub(r"[A-Za-z_][A-Za-z0-9_]*",
                      lambda m: f"[{self._unslug[m.group(0)]}]" if m.group(0) in self._unslug else m.group(0), expr)

    def describe_feature(self, name: str) -> str:
        s = self.specs.get(name)
        if s:
            if s.get("kind") == "expr":
                return f"{name} := {self._readable_expr(s['expr'])}"
            op, stream, w = s.get("op"), s.get("stream"), float(s.get("window_h") or 0)
            win = f" within the {w:g} h before t0 (plus the task's forward observation window, if any)" if w > 0 \
                  else " over the whole available history"
            if op == "exists":
                return f"{name} := " + _AGG_TEXT["exists"].format(s=f"'{stream}'") + win
            return f"{name} := {_AGG_TEXT.get(op, op)} '{stream}'{win}"
        if name in ("age", "is_female"):
            return f"{name} := patient {'age in years at t0' if name == 'age' else 'sex indicator (1 = female)'}"
        base, suffix = (name.rsplit(" [", 1) + [""])[:2]
        suffix = suffix.rstrip("]")
        if suffix == "count":
            return f"{name} := number of recorded occurrences of '{base}' before t0"
        if suffix == "time_since":
            return f"{name} := days from the most recent occurrence of '{base}' to t0"
        if suffix == "time_since_first":
            return f"{name} := days from the first recorded occurrence of '{base}' to t0"
        if suffix == "latest":
            return f"{name} := 1 if the most recent recorded value of this categorical is '{base.split(' = ')[-1]}' else 0"
        if " = " in base:
            return f"{name} := 1 if the value '{base.split(' = ')[-1]}' was ever recorded for '{base.split(' = ')[0]}' else 0"
        return f"{name} := most recent observed value of the stream '{name}' (closest to t0 within the observation window)"

    def feature_lines(self) -> list[str]:
        names = list(dict.fromkeys(self._needed_specs() + [r for r in self.refs if r not in self.specs]))
        return [self.describe_feature(n) for n in names]

    def step_order(self) -> list[str]:
        """Non-decision nodes in BFS order from the entry; unreachable ones come last."""
        g = self.graph
        order, seen, queue = [], set(), [g.entry]
        while queue:
            nid = queue.pop(0)
            if nid in seen:
                continue
            seen.add(nid)
            if g.nodes[nid].kind != "decision":
                order.append(nid)
            queue.extend(list(g.successors(nid)))
        order += [n for n in g.nodes if n not in seen and g.nodes[n].kind != "decision"]
        return order

    def step_no(self) -> dict[str, int]:
        return {nid: i + 1 for i, nid in enumerate(self.step_order())}

    def target_text(self, to: str) -> str:
        n = self.graph.nodes[to]
        if n.kind == "decision":
            return f"CONCLUDE {n.decision}" + (" (tentative)" if n.tentative else "")
        return f"go to Step {self.step_no()[to]}"

    def _cond(self, node, b) -> str:
        """Condition of one branch, without its target."""
        if b.op == "else":
            return "otherwise"
        if b.op == "truthy":
            return f"{node.attr} is true/non-zero"
        if b.op == "between":
            lo, hi = b.value
            return f"{lo:g} <= {node.attr} <= {hi:g}"
        rhs = f"[{b.value_attr}]" if b.value_attr else (f"{b.value:g}" if isinstance(b.value, (int, float)) else repr(b.value))
        return f"{node.attr} {_OPS.get(b.op, b.op)} {rhs}"

    def _taken(self, node, feats: dict):
        """First branch whose condition holds for the patient; None if a feature it compares with is missing."""
        for b in node.branches:
            if b.value_attr is None:
                met = b.matches(feats[node.attr])
            elif feats.get(b.value_attr) is None:
                return None
            else:
                met = b.matches(feats[node.attr], float(feats[b.value_attr]))
            if met:
                return b
        return None

    def step_text(self, nid: str) -> list[str]:
        """Lines of one step: header, what to read or compute, then one line per route.

        The MISSING route is listed for test and score nodes; a scorecard scores a missing feature 0."""
        n = self.graph.nodes[nid]
        k = self.step_no()[nid]
        head = f"Step {k}" + (f"  [{n.concept['name']}]" if n.concept and n.concept.get("name") else "")
        lines = [head]
        if n.kind == "test":
            lines.append(f"  Examine `{n.attr}`.")
            for b in n.branches:
                lines.append(("  - Otherwise → " if b.op == "else" else f"  - If {self._cond(n, b)} → ") + f"{self.target_text(b.to)}.")
            if n.missing_to:
                lines.append(f"  - If `{n.attr}` is MISSING → {self.target_text(n.missing_to)}.")
        elif n.kind == "score":
            terms = " + ".join(f"{w:g} × `{f}`" for f, w in n.terms)
            lines.append(f"  Compute score = {n.bias:g} + {terms}.")
            for b in n.branches:
                lines.append(("  - Otherwise → " if b.op == "else" else f"  - If score {_OPS.get(b.op, b.op)} {b.value:g} → ") + f"{self.target_text(b.to)}.")
            if n.missing_to:
                lines.append(f"  - If any input is MISSING → {self.target_text(n.missing_to)}.")
        elif n.kind == "scorecard":
            lines.append("  Compute total points (a MISSING criterion scores 0):")
            for item in n.bins:
                splits, pts = item.get("splits", []), item.get("points", [])
                edges = ["-inf"] + [f"{s:g}" for s in splits] + ["+inf"]
                buckets = "; ".join(f"[{edges[i]}, {edges[i+1]}) → {pts[i] if i < len(pts) else pts[-1]:g}" for i in range(len(edges) - 1))
                lines.append(f"    `{item.get('feature')}`: {buckets}" + (f"  ({item['rationale']})" if item.get("rationale") else ""))
            for b in n.branches:
                if b.op == "else":
                    lines.append(f"  - Otherwise → {self.target_text(b.to)}.")
                else:
                    c = f"{b.value[0]:g} <= total <= {b.value[1]:g}" if b.op == "between" else f"total {_OPS.get(b.op, b.op)} {b.value:g}"
                    lines.append(f"  - If {c} → {self.target_text(b.to)}.")
        return lines

    def edge_name(self, edge: str) -> str:
        src, _, dst = edge.partition("->")
        if not dst:
            return self.target_text(src)
        k = self.step_no().get(src)
        return f"Step {k} → {self.target_text(dst)}" if k else f"{src} → {self.target_text(dst)}"

    def purity_lines(self) -> list[str]:
        out = []
        for e, v in sorted(self.purity.items(), key=lambda kv: -sum(kv[1].values())):
            n = sum(v.values())
            out.append(f"- {self.edge_name(e)}: n={n}, " + ", ".join(f"{d} {100*v[d]/max(1,n):.0f}%" for d in self.decisions))
        return out

    def structured_skill(self) -> str:
        """The graph as a markdown skill."""
        c = self.cfg.cohort
        order = self.step_order()
        L = [f"# Skill: {self.task} — decision graph delivered by our hospital's ML modelling", "",
             "## 1. Task setting",
             f"For this task setting — {c.label_def} (index time: {c.index_def}) — our hospital's ML modelling (heuristic learning "
             f"on our own records) built the decision graph below. Allowed decisions: {', '.join(self.decisions)}.",
             "",
             "## 2. Features the graph uses, and how each is aggregated from the record",
             "Time offsets are hours before t0. A feature that cannot be computed is MISSING and takes that step's MISSING route."]
        for line in self.feature_lines():
            name, definition = line.split(" := ", 1)
            L.append(f"- `{name}` := {definition}")
        L += ["", f"## 3. Decision procedure (start at Step 1; {len(order)} steps, {sum(1 for n in self.graph.nodes.values() if n.kind=='decision')} conclusions)",
              "Every route of every step is listed; follow them literally.", "", "### Decision procedure"]
        for nid in order:
            L += [""] + self.step_text(nid)
        L += ["", "## 4. Terminal routes — how often patients ending on each route actually had each outcome (our training cases)",
              *self.purity_lines(), "",
              "## 5. How to use this skill on a new patient",
              "- Compute the Section 2 features from the record; anything not computable is MISSING.",
              "- Start at Step 1 and follow the routes literally, including MISSING routes, until a CONCLUDE.",
              "- Read the conclusion together with its route purity in Section 4.",
              "- Weigh it against the full record: the graph is a reference distilled from our data, not an order."]
        return "\n".join(L)

    def _edge_purity(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for cid, s in self.split.items():
            if s != "train":
                continue
            pred, path = self.graph.decide(self.values[cid])
            edge = f"{path[-2]}->{path[-1]}" if len(path) > 1 else path[-1]
            b = counts.setdefault(edge, {d: 0 for d in self.decisions})
            lab = self.labels.get(cid)
            if lab in b:
                b[lab] += 1
        return counts

    def case_state(self, cid: str) -> dict:
        feats = self.values.get(cid, {})
        g = self.graph
        pred, path = g.decide(feats)
        inputs = [f"{r} = {_fmt(feats[r]) if feats.get(r) is not None else 'MISSING'}" for r in self.refs]
        steps = []
        sn = self.step_no()
        for nid in path:
            n = g.nodes[nid]
            if n.kind == "decision":
                steps.append(f"CONCLUDE {n.decision}")
                continue
            head = f"Step {sn[nid]}: "
            if n.kind == "test":
                v = feats.get(n.attr)
                if v is None:
                    steps.append(head + f"{n.attr} is MISSING")
                else:
                    taken = self._taken(n, feats)
                    if taken is None:
                        cond = "the feature it is compared with is MISSING"
                    elif taken.op == "else":
                        failed = [self._cond(n, b) for b in n.branches if b.op != "else"]
                        cond = "not (" + ") and not (".join(failed) + ")" if failed else "default route"
                    else:
                        cond = self._cond(n, taken)
                    steps.append(head + f"{n.attr} = {_fmt(v)}, {cond}")
            elif n.kind == "scorecard":
                total = 0.0
                for item in n.bins:
                    fv = feats.get(item.get("feature"))
                    if fv is None:
                        continue
                    splits, pts = item.get("splits", []), item.get("points", [0])
                    idx = sum(1 for s_ in splits if float(fv) >= s_)
                    total += pts[idx] if idx < len(pts) else pts[-1]
                steps.append(head + f"scorecard total = {total:g}")
            elif n.kind == "score":
                steps.append(head + "linear score computed")
        edge = f"{path[-2]}->{path[-1]}" if len(path) > 1 else path[-1]
        pur = self.purity.get(edge)
        n = sum(pur.values()) if pur else 0
        probs = {d: (pur[d] + 1) / (n + len(self.decisions)) for d in self.decisions} if pur else \
                {d: (0.75 if d == pred else 0.25 / (len(self.decisions) - 1)) for d in self.decisions}
        support = (f"among our training cases that ended on this same route (n={n}): " +
                   ", ".join(f"{d} {100*pur[d]/max(1,n):.0f}%" for d in self.decisions)) if pur else "no training case ended on this route"
        return {"decision": pred, "path": path, "edge": edge, "inputs": inputs, "steps": steps,
                "purity_probs": probs, "support": support, "edge_name": self.edge_name(edge)}

    def state_text(self, st: dict) -> str:
        return ("Graph inputs computed for this patient:\n  " + "\n  ".join(st["inputs"]) +
                "\nPath through the decision procedure (ends at " + st["edge_name"] + "):\n  " + "\n  → ".join(st["steps"]) +
                f"\nGraph recommendation: {st['decision']}  ({st['support']})")
