"""Fits on training cases: weights of score nodes; bins, points and cutoffs of scorecards."""
from __future__ import annotations

from numbers import Real


def fit_sparse_score(cases, features, target_decision, C: float = 0.5):
    """L1 logistic fit of `target_decision` against all other labels.

    Returns ([(feature, weight)], bias) in raw feature units, where score >= 0 predicts the target,
    or None without a usable fit. Missing values are set to the train median for fitting; the score
    node itself sends them to missing_to.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    # numeric features only
    features = [f for f in features if all(
        c.features.get(f) is None or isinstance(c.features.get(f), Real)
        for c in cases
    )]
    if not features:
        return None
    X, y = [], []
    for c in cases:
        X.append([c.features.get(f) for f in features])
        y.append(1 if c.label == target_decision else 0)
    if sum(y) < 10 or sum(y) > len(y) - 10:            # at least 10 cases per class
        return None
    X = np.array(X, dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xi = np.where(np.isnan(X), med, X)
    mu, sd = Xi.mean(0), Xi.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Xs = (Xi - mu) / sd
    # l1_ratio=1.0 selects L1 in sklearn >= 1.8
    clf = LogisticRegression(
        solver="liblinear", l1_ratio=1.0, C=C,
        class_weight="balanced", max_iter=200,
    ).fit(Xs, y)
    # needs at least one true positive and one true negative on train
    target = np.asarray(y, dtype=bool)
    predicted = np.asarray(clf.decision_function(Xs) >= 0, dtype=bool)
    if (not predicted.any() or predicted.all()
            or not np.any(predicted & target)
            or not np.any(~predicted & ~target)):
        return None
    ws, bs = clf.coef_[0], float(clf.intercept_[0])
    w = ws / sd                                        # back to raw units
    b = bs - float((ws * mu / sd).sum())
    terms = [(features[i], round(float(w[i]), 5)) for i in range(len(features)) if abs(w[i]) > 1e-9]
    if not terms:
        return None
    return terms, round(b, 5)


import logging

logging.getLogger("cvxpy").setLevel(logging.CRITICAL)
# optbinning 0.20 calls check_array(force_all_finite=...), named ensure_all_finite in recent sklearn;
# patch before optbinning is imported
import sklearn.utils as _sku
import sklearn.utils.validation as _skv
_ORIG_CHECK_ARRAY = _sku.check_array
def _check_array_compat(*a, **k):
    if "force_all_finite" in k:
        k["ensure_all_finite"] = k.pop("force_all_finite")
    return _ORIG_CHECK_ARRAY(*a, **k)
_sku.check_array = _check_array_compat
_skv.check_array = _check_array_compat

import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402


def _bacc(y: np.ndarray, pred: np.ndarray) -> float:
    """Binary balanced accuracy; 0.0 if y has one class."""
    y = y.astype(bool); pred = pred.astype(bool)
    p, n = y.sum(), (~y).sum()
    if p == 0 or n == 0:
        return 0.0
    tpr = (pred & y).sum() / p
    tnr = (~pred & ~y).sum() / n
    return float(0.5 * (tpr + tnr))


def _best_cutoff(total: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(cutoff, balanced accuracy) for the best rule total >= cutoff."""
    cands = np.unique(total)
    # lowest total, midpoints, one above the highest total
    grid = np.concatenate([[cands[0]], (cands[:-1] + cands[1:]) / 2, [cands[-1] + 1]]) if len(cands) > 1 \
        else np.array([cands[0], cands[0] + 1])
    best_c, best_b = grid[0], -1.0
    for c in grid:
        b = _bacc(y, total >= c)
        if b > best_b:
            best_b, best_c = b, c
    return float(best_c), float(best_b)


class ScoreCardSuggester:
    """OptBinning bins, points and cutoffs for one target decision against the rest."""

    def __init__(self, train, target_decision: str, max_bins: int = 4, min_bin_frac: float = 0.05):
        self.target = target_decision
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self._cases = train
        self.ids = [c.id for c in train]
        self.y = np.array([1 if c.label == target_decision else 0 for c in train], dtype=int)
        self._bin_cache: dict[str, dict] = {}          # "feature|direction" -> bin_feature result

    def _col(self, feature: str) -> np.ndarray:
        return np.array([c.features.get(feature, np.nan) for c in self._cases], dtype=float)

    def coverage(self, feature: str) -> float:
        x = self._col(feature)
        return float(np.isfinite(x).mean())

    def bin_feature(self, feature: str, direction: int = 0) -> dict | None:
        """OptBinning cut points of one feature: {"splits", "event_rate" per bucket}, or None.

        direction: +1 / -1 forces a rising / falling event rate, 0 = OptBinning default.
        """
        key = f"{feature}|{direction}"
        if key in self._bin_cache:
            return self._bin_cache[key]
        from optbinning import OptimalBinning
        x = self._col(feature)
        mask = np.isfinite(x)
        if mask.sum() < 20 or len(np.unique(x[mask])) < 3 or self.y[mask].sum() in (0, int(mask.sum())):
            self._bin_cache[key] = None
            return None
        trend = {1: "ascending", -1: "descending"}.get(int(direction or 0))
        ob = OptimalBinning(name=feature, dtype="numerical", solver="cp",
                            max_n_bins=self.max_bins, min_bin_size=self.min_bin_frac,
                            **({"monotonic_trend": trend} if trend else {}))
        try:
            ob.fit(x[mask], self.y[mask])
        except Exception:
            self._bin_cache[feature] = None
            return None
        splits = [round(float(s), 4) for s in (ob.splits.tolist() if ob.splits is not None else [])]
        bt = ob.binning_table.build()
        rates = [float(r) for r in bt["Event rate"].tolist()[:len(splits) + 1]]   # drops Special, Missing, Totals
        out = {"splits": splits, "event_rate": rates}
        self._bin_cache[key] = out
        return out

    def suggest_bin(self, feature: str, base_scores=None, direction: int = 0) -> dict | None:
        """One bin for a feature with its points and the card cutoff, or None.

        base_scores: points of the other bins per training case; None = no other bins.
        Returns {"feature", "splits", "points", "cutoff", "event_rate", "bacc", "dbacc", "mono"}:
        dbacc = gain in balanced accuracy over the other bins, mono = +1 / -1 / 0 for points that
        rise / fall / do neither across buckets.
        """
        b = self.bin_feature(feature, direction)
        if not b or not b["splits"]:
            return None
        splits, rates = b["splits"], b["event_rate"]
        # points 0..k-1 by ascending event rate
        order = np.argsort(np.argsort(rates))
        points = [int(r) for r in order]
        mono = 1 if all(points[i] <= points[i + 1] for i in range(len(points) - 1)) else (
               -1 if all(points[i] >= points[i + 1] for i in range(len(points) - 1)) else 0)
        x = self._col(feature)
        bucket = np.array([sum(1 for s in splits if (v >= s)) if np.isfinite(v) else -1 for v in x])
        add = np.array([points[bi] if bi >= 0 else 0 for bi in bucket], dtype=float)   # missing = 0 points
        base = np.zeros(len(x)) if base_scores is None else np.asarray(base_scores, dtype=float)
        cutoff, bacc = _best_cutoff(base + add, self.y)
        base_bacc = _best_cutoff(base, self.y)[1] if base_scores is not None else _bacc(self.y, base >= 1)
        return {"feature": feature, "splits": splits, "points": points, "cutoff": round(cutoff, 3),
                "event_rate": [round(r, 3) for r in rates], "bacc": round(bacc, 4),
                "dbacc": round(bacc - base_bacc, 4), "mono": mono}

    def suggest_card(self, features: list[str]) -> dict | None:
        """Scorecard over several features: {"bins", "cutoff", "bacc"}, or None.

        An approximate joint fit: points come from an OptBinning logistic scorecard and are rounded to
        integers. Missing values are mean-imputed for that fit and score 0 points in the card.
        """
        from optbinning import Scorecard, BinningProcess
        from sklearn.linear_model import LogisticRegression
        feats = [f for f in features if self.coverage(f) > 0.1]
        if not feats:
            return None
        X = pd.DataFrame({f: self._col(f) for f in feats})
        try:
            from harness import NUM_THREADS
            bp = BinningProcess(feats, max_n_bins=self.max_bins, min_bin_size=self.min_bin_frac,
                                n_jobs=NUM_THREADS or None)
            sc = Scorecard(binning_process=bp, estimator=LogisticRegression(max_iter=1000),
                           scaling_method="min_max", scaling_method_params={"min": 0, "max": 10})
            sc.fit(X.fillna(X.mean()), self.y)
            tb = sc.table(style="detailed")
        except Exception:
            return None
        import re
        bins = []
        for f in feats:
            sub = tb[(tb["Variable"] == f) & (~tb["Bin"].astype(str).isin(["Special", "Missing"]))]
            if sub.empty:
                continue
            pts_real = sub["Points"].tolist()
            # OptBinning gives high points to low event rates; flipped here
            hi = max(pts_real)
            points = [int(round(hi - p)) for p in pts_real]
            # splits parsed from the bin labels
            bounds = []
            for s in sub["Bin"].astype(str).tolist():
                bounds += [float(t) for t in re.findall(r"-?\d+\.?\d*", s.replace("inf", ""))]
            splits = sorted(set(round(b, 4) for b in bounds))
            if len(points) == len(splits) + 1:                  # one value per bucket
                bins.append({"feature": f, "splits": splits, "points": points})
        if not bins:
            return None
        total = np.zeros(len(self.ids))
        for bn in bins:
            x = self._col(bn["feature"])
            bucket = [sum(1 for s in bn["splits"] if (v >= s)) if np.isfinite(v) else -1 for v in x]
            total += np.array([bn["points"][bi] if bi >= 0 else 0 for bi in bucket], dtype=float)
        cutoff, bacc = _best_cutoff(total, self.y)
        return {"bins": bins, "cutoff": round(cutoff, 3), "bacc": round(bacc, 4)}
