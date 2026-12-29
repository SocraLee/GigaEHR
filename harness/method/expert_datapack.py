"""Train-side statistics and fits shown to the experts; no LLM calls."""
from __future__ import annotations

import collections
import json

from harness.engine import diagnose
from harness.engine.fit_tools import fit_sparse_score
from harness.method.expert_io import Ctx


def _bacc(results, decisions):
    classes = sorted(decisions)
    by = {c: [0, 0] for c in classes}                       # [correct, total]
    for r in results:
        if r.label in by:
            by[r.label][1] += 1
            if r.correct:
                by[r.label][0] += 1
    accs = [c / t for c, t in by.values() if t]
    return sum(accs) / len(accs) if accs else 0.0


def _feature_train_diag(spec, train):
    pairs = [(spec.evaluate(c), c.label) for c in train]
    have = [(v, l) for v, l in pairs if v is not None]
    cov = len(have) / len(train) if train else 0
    if not have:
        return "coverage 0% — NULL on all train; drop or redefine."
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v, _ in have):
        counts = {}
        for value, label in have:
            counts.setdefault(str(value), {}).setdefault(label, 0)
            counts[str(value)][label] += 1
        return f"coverage {cov:.0%}, categorical counts-by-label {json.dumps(counts, sort_keys=True)}"
    by = {}
    for v, l in have:
        by.setdefault(l, []).append(v)
    means = "  ".join(f"{l}:{sum(vs)/len(vs):.3g}" for l, vs in sorted(by.items()))
    res = diagnose._best_threshold(have)
    cut = f"best split at {res[0]} (power {res[1]})" if res else "no clean cut"
    return f"coverage {cov:.0%}, mean-by-label[{means}], {cut}"


def _threshold_feedback(proposals, train):
    """Best separating cut on train for every attribute a proposal thresholds, as text."""
    attrs, seen, lines = [], set(), []
    threshold_ops = {"lt", "le", "gt", "ge", "between"}
    for p in proposals:
        for e in p.get("edits", []):
            if (e.get("attr") and
                    (e.get("op") in threshold_ops or
                     (e.get("type") == "InsertRouter" and e.get("mode", "numeric") == "numeric"))):
                attrs.append(e["attr"])
            for c in e.get("conds", []) or []:
                if c.get("attr") and c.get("op") in threshold_ops:
                    attrs.append(c["attr"])
    for a in attrs:
        if a in seen:
            continue
        seen.add(a)
        lines.append("  " + diagnose.feature_separation(train, a).replace("\n", "\n  "))
    return "\n".join(lines)


def _top_splits(graph, train, train_results, ev, decisions, feature_names, gate=None):
    """Top 3 single-condition entry overrides as text, ranked by train gain in the gate metric (auroc or bacc).

    Only features with at least 20 non-missing values and 3 distinct ones are searched.
    """
    from harness.engine.edits import InsertOverride
    metric = getattr(gate, "metric", "bacc") if gate is not None else "bacc"
    def _sc(g, res=None):
        if metric == "auroc":
            return gate.edge_auroc(g, train)
        return _bacc(res if res is not None else ev.evaluate(g, train), decisions)
    base = _sc(graph, train_results)
    cands = []
    candidates = list(feature_names)
    for f in candidates:
        pairs = [(c.features.get(f), c.label) for c in train if c.features.get(f) is not None]
        if len(pairs) < 20:
            continue
        pairs = diagnose._numeric_pairs(pairs)
        if pairs is None or len({v for v, _ in pairs}) < 3:
            continue
        res = diagnose._best_threshold(pairs)
        if not res:
            continue
        cut = res[0]
        for op in ("ge", "lt"):                             # side of the cut
            if not any((v >= cut if op == "ge" else v < cut) for v, _ in pairs):
                continue
            best = None
            for dec in decisions:
                try:
                    cand = InsertOverride([(f, op, cut)], dec).apply(graph)
                    d = _sc(cand) - base
                except Exception:
                    continue
                if best is None or d > best[0]:
                    best = (d, dec)
            if best and best[0] > 1e-9:
                cands.append((best[0], f, op, round(float(cut), 4), best[1]))
    cands.sort(key=lambda x: -x[0])
    top = cands[:3]
    if not top:
        return ""
    lab = "Δauroc" if metric == "auroc" else "Δbacc"
    return "\n".join(f"  {f} {op} {cut} → {dec}   ({lab} {d:+.3f})" for d, f, op, cut, dec in top)


def build_datapack(ctx: Ctx) -> dict:
    """{"top_splits": text} for the current graph; "" if it could not be computed."""
    dp = {}
    try:
        dp["top_splits"] = _top_splits(ctx.graph, ctx.train, ctx.train_results, ctx.ev,
                                       ctx.decisions, ctx.feature_names, ctx.gate)
    except Exception as exc:
        print(f"[datapack] top_splits unavailable: {exc}")
        dp["top_splits"] = ""
    return dp


def optbinning_review(train, features, target) -> str:
    """OptBinning fit of a proposed scorecard's features against target (one-vs-rest), as text; "" on failure."""
    try:
        from harness.engine.fit_tools import ScoreCardSuggester
        S = ScoreCardSuggester(train, target, max_bins=3)
        feats = [f for f in features if S.coverage(f) > 0.1]
        if not feats:
            return f"OptBinning: none of {features} has enough coverage on TRAIN to fit against '{target}'."
        lines = [f"OptBinning fit of {feats} vs '{target}' (one-vs-rest; balanced-acc objective):"]
        card = S.suggest_card(feats)
        if card:
            lines.append(f"  whole-card cutoff {card['cutoff']} (train bacc {card['bacc']}):")
            for b in card["bins"]:
                lines.append(f"    {b['feature']}: splits {b['splits']} points {b['points']}")
        for f in feats[:5]:
            sb = S.suggest_bin(f)
            if sb:
                mono = {1: " ↑rising", -1: " ↓falling"}.get(sb.get("mono", 0), " non-monotone")
                lines.append(f"  per-feature {f}: splits {sb['splits']} pts {sb['points']} "
                             f"cutoff {sb['cutoff']} (bacc {sb['bacc']}, Δ {sb['dbacc']}){mono}")
        return "\n".join(lines) if len(lines) > 1 else ""
    except Exception:
        return ""


def resolve_requests(ctx: Ctx, requests) -> dict:
    """Run this round's requests; the results are shown in the next round.

    {"recall" | "cart" | "score" | "diagnostic": [{"rationale", "result", ...}]};
    recall entries carry "candidates" in place of "result".
    """
    pool = {"recall": [], "cart": [], "score": [], "diagnostic": []}
    recalls = 0
    for r in requests:
        kind, target, rat = r.get("kind"), r.get("target"), r.get("rationale", "")
        try:
            if kind == "recall" and ctx.broker is not None \
                    and ctx.broker.budget_left() > 0:
                recalls += 1
                found = ctx.broker.recall([str(target)], current_features=ctx.feature_names)
                cs = []
                for q, lst in found.items():
                    for c in lst:
                        dist = (f"median={c.get('median')} p10={c.get('p10')} p90={c.get('p90')}"
                                if c.get("type") == "numeric" else "presence/absence")
                        label = c["name"] + (f" — {c['title']}" if c.get("title") else "")
                        cs.append(f"{label} [{c['type']}, cov {c.get('coverage')}, {dist}]")
                if cs:
                    pool["recall"].append({"request": target, "rationale": rat, "candidates": cs})
            elif kind == "cart":
                sub = diagnose.cases_under_node(ctx.train_results, str(target)) or ctx.train_results
                tree = diagnose.fit_tree(sub, ctx.feature_names, 2)
                pool["cart"].append({"node": target, "rationale": rat, "result": tree, "n": len(sub)})
            elif kind == "score":
                feats = r.get("extra", {}).get("features") or ([str(target)] if target else [])
                dec = r.get("extra", {}).get("decision")
                if feats and dec in ctx.decisions:
                    fitted = fit_sparse_score(ctx.train, [str(x) for x in feats], dec)
                    if fitted:
                        terms, bias = fitted
                        body = " ".join(f"{w:+.3g}·{f}" for f, w in terms)
                        pool["score"].append({"rationale": rat,
                                              "result": f"{bias:+.3g} {body} (≥0 → {dec})",
                                              "features": [f for f, _ in terms], "decision": dec})
            elif kind == "diagnostic":
                spec = r.get("extra", {}) or {}
                req = {"tool": spec.get("tool", "decision_mix"), "subset": spec.get("subset", {}),
                       "feature": spec.get("feature"), "depth": spec.get("depth")}
                desc, fb = diagnose.run_diagnostic(req, ctx.train_results, ctx.feature_names)
                pool["diagnostic"].append({"request": target, "rationale": rat, "result": f"{desc}: {fb}"})
        except Exception:
            continue
    return pool


def impure_edges(graph, train, ev, min_support: int = 30, min_minority: int = 5) -> list[dict]:
    """Edges into a decision node, lowest purity first.

    Purity is the share of train cases on the edge whose label is that decision. Edges with fewer than
    min_support cases or min_minority misrouted cases are left out.
    """
    results = ev.evaluate(graph, train)
    by_case = {c.id: c for c in train}
    arrivals: dict = {}
    for r in results:
        for parent, child in zip(r.path, r.path[1:]):
            node = graph.nodes.get(parent)
            if node is None:
                continue
            for i, br in enumerate(node.branches):
                if br.to == child:
                    arrivals.setdefault((parent, i), []).append(by_case[r.id])
                    break
            else:
                if node.missing_to == child:
                    arrivals.setdefault((parent, "missing"), []).append(by_case[r.id])
    out = []
    for (parent, branch), cases in arrivals.items():
        node = graph.nodes[parent]
        child = node.missing_to if branch == "missing" else node.branches[int(branch)].to
        target = graph.nodes.get(child)
        if target is None or target.kind != "decision":
            continue
        hit = sum(1 for c in cases if c.label == target.decision)
        minority = len(cases) - hit
        if len(cases) < min_support or minority < min_minority:
            continue
        out.append({"on_node": parent, "on_branch": branch, "decision": target.decision,
                    "purity": round(hit / len(cases), 4), "support": len(cases),
                    "wrong_here": minority})
    return sorted(out, key=lambda e: (e["purity"], -e["support"]))


def edge_cases(graph, train, ev, on_node, on_branch) -> list:
    """Train cases that travel along one edge."""
    child = (graph.nodes[on_node].missing_to if on_branch == "missing"
             else graph.nodes[on_node].branches[int(on_branch)].to)
    out = []
    by_id = {c.id: c for c in train}
    for r in ev.evaluate(graph, train):
        for parent, kid in zip(r.path, r.path[1:]):
            if parent == on_node and kid == child:
                out.append(by_id[r.id])
                break
    return out


def fit_purifying_score(graph, train, ev, edge, feature_names):
    """Fit an L1 score on the train cases of one edge; returns (edit, target, number of cases) or None.

    The target is the most common label among the misrouted cases.
    """
    from harness.engine.fit_tools import fit_sparse_score
    from harness.engine.edits import InsertScoreOverride

    cases = edge_cases(graph, train, ev, edge["on_node"], edge["on_branch"])
    if not cases:
        return None
    wrong = [c for c in cases if c.label != edge["decision"]]
    if not wrong:
        return None
    target = collections.Counter(c.label for c in wrong).most_common(1)[0][0]
    fitted = fit_sparse_score(cases, list(feature_names), target)
    if not fitted:
        return None
    terms, bias = fitted
    return InsertScoreOverride(terms, bias, target, None, edge["on_node"], edge["on_branch"]), target, len(cases)


def fit_purifying_tree(graph, train, ev, edge, feature_names, depth: int = 3, min_leaf: int = 20):
    """Fit a shallow CART on the train cases of one edge; returns (edit, target, number of cases) or None.

    The target is the most common label among the misrouted cases. Missing values take the train median
    in the fit; in the graph they keep the edge's original route.
    """
    import statistics as st

    from harness.engine.edits import InsertTree

    cases = edge_cases(graph, train, ev, edge["on_node"], edge["on_branch"])
    wrong = [c for c in cases if c.label != edge["decision"]]
    if len(cases) < 2 or not wrong:
        return None
    target = collections.Counter(c.label for c in wrong).most_common(1)[0][0]
    feats = list(feature_names)
    med = {}
    for f in feats:
        xs = [c.features[f] for c in train if isinstance(c.features.get(f), (int, float))]
        med[f] = st.median(xs) if xs else 0.0
    X = [[float(c.features[f]) if isinstance(c.features.get(f), (int, float)) else med[f]
          for f in feats] for c in cases]
    y = [c.label == target for c in cases]
    if len(set(y)) < 2:
        return None
    from sklearn.tree import DecisionTreeClassifier
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf,
                                 class_weight="balanced", random_state=0).fit(X, y)
    t = clf.tree_
    if t.node_count < 3:                      # no split
        return None

    def node(i):
        if t.feature[i] < 0:
            return {"divert": bool(t.value[i][0][1] > t.value[i][0][0])}
        return {"feature": feats[t.feature[i]], "threshold": float(t.threshold[i]),
                "left": node(t.children_left[i]), "right": node(t.children_right[i])}

    tree = node(0)
    if "divert" in tree:
        return None
    return InsertTree(tree, target, edge["on_node"], edge["on_branch"]), target, len(cases)


def purify_task_block(edge: dict) -> str:
    """Extra instruction for the tool expert on a purification step."""
    return (
        f"\n\nMANDATORY TASK THIS ROUND — purify one edge.\n"
        f"Edge ({edge['on_node']}, branch {edge['on_branch']!r}) sends {edge['support']} TRAIN cases to "
        f"'{edge['decision']}', but only {edge['purity']:.0%} of them belong there: "
        f"{edge['wrong_here']} are misrouted.\n"
        f"Propose ONE InsertScoreCard spliced onto THAT edge — set \"on_node\":\"{edge['on_node']}\" and "
        f"\"on_branch\":{json.dumps(edge['on_branch'])} — scoring the cases that arrive there so the "
        f"misrouted ones are pulled out to the decision they actually belong to. The residual signal here "
        f"is spread thin, which is exactly what a multi-factor card captures and a single threshold "
        f"cannot. This proposal is required; you may add others alongside it."
    )
