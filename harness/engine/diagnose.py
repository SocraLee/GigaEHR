"""Diagnostic tools the agents can call; they take training results and return text."""
from __future__ import annotations

from collections import Counter
from numbers import Real


def _numeric_pairs(pairs):
    """(float value, label) pairs, or None if empty or any value is not numeric."""
    if not pairs or not all(isinstance(value, Real) for value, _ in pairs):
        return None
    return [(float(value), label) for value, label in pairs]


def cases_under_node(results, node_id):
    """Results whose path visits node_id."""
    return [r for r in results if node_id in (r.path or [])]


def cases_where(results, feature, op, value):
    """Results with `feature op value`, op in lt/le/gt/ge/eq/truthy; a missing feature never matches."""
    out = []
    for r in results:
        v = r.features.get(feature)
        if v is None:
            continue
        try:
            ok = {"lt": v < value, "le": v <= value, "gt": v > value, "ge": v >= value,
                  "eq": v == value, "truthy": bool(v)}[op]
        except Exception:
            ok = False
        if ok:
            out.append(r)
    return out


def _class_weights(labels):
    """{class: 1 / count}."""
    c = Counter(labels)
    return {k: 1.0 / v for k, v in c.items()}


def _gini(labels, w):
    """Gini impurity with class weights w."""
    if not labels:
        return 0.0
    mass = Counter()
    for l in labels:
        mass[l] += w[l]
    tot = sum(mass.values())
    return 1.0 - sum((m / tot) ** 2 for m in mass.values())


def _best_threshold(pairs):
    """Single cut with the largest class-weighted Gini reduction over (value, label) pairs.

    Returns (cut, gain, left mix, right mix) or None; left is value < cut, gain is the share of
    the parent impurity removed (0 to 1).
    """
    pairs = sorted((float(v), l) for v, l in pairs if v is not None)
    if len(pairs) < 4:
        return None
    labels = [l for _, l in pairs]
    w = _class_weights(labels)
    wtot = sum(w[l] for l in labels)
    parent = _gini(labels, w)
    if parent == 0:
        return None
    n = len(pairs)
    best = None
    for i in range(1, n):
        if pairs[i][0] == pairs[i - 1][0]:
            continue
        left, right = labels[:i], labels[i:]
        wl = sum(w[l] for l in left) / wtot
        g = parent - wl * _gini(left, w) - (1 - wl) * _gini(right, w)
        if best is None or g > best[1]:
            cut = round((pairs[i][0] + pairs[i - 1][0]) / 2, 4)
            best = (cut, g, left[:], right[:])
    if best is None:
        return None
    cut, g, left, right = best
    return cut, round(g / parent, 3), _mix(left), _mix(right)


def _mix(labels):
    n = len(labels)
    return {k: round(v / n, 2) for k, v in Counter(labels).most_common()}


def node_error_concentration(results, top=6):
    """Nodes with the most misclassified cases: [(node id, wrong, cases through, error rate)]."""
    through, wrong = Counter(), Counter()
    for r in results:
        for nid in set(r.path or []):
            through[nid] += 1
            if not r.correct:
                wrong[nid] += 1
    rows = []
    for nid, w in wrong.most_common(top):
        t = through[nid]
        rows.append((nid, w, t, round(w / t, 2) if t else 0.0))
    return rows


def _balanced_acc(results):
    """(balanced accuracy, {class: recall})."""
    tot, hit = Counter(), Counter()
    for r in results:
        tot[r.label] += 1
        if r.correct:
            hit[r.label] += 1
    recall = {k: round(hit[k] / tot[k], 2) for k in tot}
    bal = sum(recall.values()) / len(recall) if recall else 0.0
    return bal, recall


def snapshot(results, graph=None, gate=None, train=None):
    """Text summary of the training results: scores, label mix, nodes with the most errors.

    With an auroc gate the first score is the edge-purity AUROC on `train`.
    """
    n = len(results)
    bal, recall = _balanced_acc(results)
    mix = _mix([r.label for r in results])
    conc = node_error_concentration(results)
    head = f"train n={n}, BALANCED acc={bal:.3f}  (per-class recall: {recall})"
    if gate is not None and getattr(gate, "metric", "bacc") == "auroc" and graph is not None and train:
        try:
            head = (f"train n={n}, GATE SCORE (edge-purity AUROC)={gate.edge_auroc(graph, train):.3f}"
                    f"  — this is what accepts an edit; balanced acc={bal:.3f}"
                    f"  (per-class recall: {recall})")
        except Exception:
            pass
    lines = [head,
             f"doctor decision mix: {mix}",
             "per-node error concentration (node: wrong/through = wrong-rate):"]
    for nid, w, t, fr in conc:
        concept = None
        if graph is not None and nid in graph.nodes:
            concept = (graph.nodes[nid].concept or {}).get("name")
        label = f"{nid} [{concept}]" if concept else nid
        lines.append(f"  {label}: {w}/{t} = {fr}")
    return "\n".join(lines)


def decision_mix(subset):
    """Counts of true labels and of predictions in the subset."""
    n = len(subset)
    if not n:
        return "empty subset"
    mix = Counter(r.label for r in subset)
    pred = Counter(r.predicted for r in subset)
    return (f"subset n={n}\n  doctor mix: {dict(mix.most_common())}\n"
            f"  graph currently predicts: {dict(pred.most_common())}")


def feature_separation(subset, feature):
    """Coverage, best single cut and label mix on each side; value counts for a categorical feature."""
    pairs = [(r.features.get(feature), r.label) for r in subset]
    have = [p for p in pairs if p[0] is not None]
    cov = len(have) / len(subset) if subset else 0
    numeric = _numeric_pairs(have)
    if have and numeric is None:
        counts = {}
        for value, label in have:
            counts.setdefault(str(value), Counter())[label] += 1
        rendered = {value: dict(labels) for value, labels in sorted(counts.items())}
        return (f"{feature}: coverage {cov:.0%}, categorical — numeric threshold not applicable; "
                f"counts-by-label {rendered}")
    res = _best_threshold(numeric or [])
    if res is None:
        return f"{feature}: coverage {cov:.0%} — not enough signal / values to suggest a cut"
    cut, power, lmix, rmix = res
    return (f"{feature}: coverage {cov:.0%}, separating power {power} "
            f"(class-weighted Gini impurity reduction of the best single split, relative to parent "
            f"impurity; 0=useless, 1=perfectly separates the classes)\n"
            f"  suggested cut {feature} < {cut}: left {lmix}  |  right {rmix}")


def fit_tree(subset, feature_names, depth=2):
    """Shallow CART on the labels of the subset, printed as text."""
    X, y, names = _matrix(subset, feature_names)
    if X is None:
        return "fit_tree: not enough labeled cases / features"
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
    except Exception:
        return "fit_tree: sklearn unavailable"
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(5, len(subset) // 20),
                                 class_weight="balanced", random_state=0).fit(X, y)
    txt = export_text(clf, feature_names=list(names), max_depth=depth)
    from sklearn.metrics import balanced_accuracy_score
    bal = balanced_accuracy_score(y, clf.predict(X))
    return (f"shallow CART draft (depth {depth}) on n={len(subset)}, balanced-acc {bal:.3f} "
            f"— DRAFT ONLY, adopt splits you can justify:\n{txt}")


def xgb_cues(subset, feature_names, top=5):
    """Top XGBoost feature importances on the subset, each with its best single cut."""
    X, y, names = _matrix(subset, feature_names)
    if X is None:
        return "xgb_cues: not enough labeled cases / features"
    try:
        from xgboost import XGBClassifier
        from sklearn.utils.class_weight import compute_sample_weight
    except Exception:
        return "xgb_cues: xgboost unavailable"
    classes = sorted(set(y))
    remap = {c: i for i, c in enumerate(classes)}
    y2 = [remap[v] for v in y]
    sw = compute_sample_weight("balanced", y2)
    from harness import NUM_THREADS
    clf = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.1,
                        eval_metric="mlogloss", random_state=0,
                        n_jobs=(NUM_THREADS or 0) or None,   # None = library default
                        ).fit(X, y2, sample_weight=sw)
    imp = sorted(zip(names, clf.feature_importances_), key=lambda t: -t[1])[:top]
    lines = [f"top cues a black box uses on this subset (n={len(subset)}):"]
    for nm, im in imp:
        if im <= 0:
            continue
        sep = feature_separation(subset, nm).splitlines()
        cut = sep[1].strip() if len(sep) > 1 else ""
        lines.append(f"  {nm}: importance {im:.2f}   {cut}")
    return "\n".join(lines)


def error_tree(subset, feature_names, depth=2):
    """Shallow CART with classes <label>_correct / <label>_WRONG, printed as text."""
    ys = [f"{r.label}_{'correct' if r.correct else 'WRONG'}" for r in subset]
    if len(set(ys)) < 2 or len(subset) < 10:
        return "error_tree: not enough cases / outcome classes in this subset"
    X, names = _numeric_matrix(subset, feature_names)
    if X is None:
        return "error_tree: no numeric features in this subset"
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
    except Exception:
        return "error_tree: sklearn unavailable"
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(5, len(subset) // 20),
                                 class_weight="balanced", random_state=0).fit(X, ys)
    txt = export_text(clf, feature_names=list(names), max_depth=depth)
    mix = _mix(ys)
    per = []
    for lab in sorted({r.label for r in subset}):
        tot = sum(1 for r in subset if r.label == lab)
        cor = sum(1 for r in subset if r.label == lab and r.correct)
        per.append(f"{lab}: {cor}/{tot} correct ({cor / tot:.0%})" if tot else f"{lab}: n=0")
    return (f"error_tree (depth {depth}) on n={len(subset)} — splits the subset by OUTCOME "
            f"(<label>_correct vs <label>_WRONG), i.e. WHO the graph gets wrong and where.\n"
            f"  current accuracy here — {' | '.join(per)}\n"
            f"  outcome mix: {mix}\n{txt}")


def _numeric_matrix(subset, feature_names):
    """(rows, names) of the numeric features, median-imputed; (None, None) if there are none."""
    names = []
    for feature in feature_names:
        observed = [r.features.get(feature) for r in subset if r.features.get(feature) is not None]
        if observed and all(isinstance(value, Real) for value in observed):
            names.append(feature)
    if not names:
        return None, None

    rows = [[r.features.get(feature) for feature in names] for r in subset]
    import statistics
    cols = list(zip(*rows))
    med = [statistics.median(value for value in column if value is not None) for column in cols]
    X = [[float(value if value is not None else med[j]) for j, value in enumerate(row)] for row in rows]
    return X, names


def _matrix(subset, feature_names):
    """(rows, labels, names), or three None with < 10 cases, one class or no numeric feature."""
    ys = [r.label for r in subset]
    if len(set(ys)) < 2 or len(subset) < 10:
        return None, None, None
    X, names = _numeric_matrix(subset, feature_names)
    if X is None:
        return None, None, None
    return X, ys, names


def run_diagnostic(request, results, feature_names):
    """Run one tool request; returns (subset description, tool output).

    request: {"tool", "subset", "feature" or "depth" if the tool takes one}.
    subset: {"node": id} | {"where": {"feature", "op", "value"}} | {} for all training cases.
    tool: decision_mix | feature_separation | fit_tree | error_tree | xgb_cues | cases_where.
    """
    tool = request.get("tool")
    sub = request.get("subset") or {}
    if "node" in sub:
        subset = cases_under_node(results, sub["node"]); sd = f"under node {sub['node']}"
    elif "where" in sub:
        w = sub["where"]; subset = cases_where(results, w["feature"], w["op"], w.get("value"))
        sd = f"where {w['feature']} {w['op']} {w.get('value')}"
    else:
        subset = list(results); sd = "all train"
    if tool == "decision_mix":
        fb = decision_mix(subset)
    elif tool == "feature_separation":
        fb = feature_separation(subset, request["feature"])
    elif tool == "fit_tree":
        fb = fit_tree(subset, feature_names, int(request.get("depth", 2)))
    elif tool == "error_tree":
        fb = error_tree(subset, feature_names, int(request.get("depth", 2)))
    elif tool == "xgb_cues":
        fb = xgb_cues(subset, feature_names)
    elif tool == "cases_where":
        fb = decision_mix(subset)
    else:
        fb = f"unknown tool '{tool}'"
    return sd, fb
