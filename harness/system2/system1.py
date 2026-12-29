"""System 1 probabilities: the edge-conditioned L1 head, C chosen on validation, a Platt map fitted on validation, and the
per-input terms behind one patient's probability."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

from harness.engine.confidence import ConfidenceHeadConfig, graph_feature_names, select_confidence_head, evaluate_confidence_head
from harness.system2.record import _fmt
from harness.utils.types import Case

EPS = 1e-6              # head probabilities are clipped to [EPS, 1 - EPS] before the Platt map
SMALL_TERM = 0.005      # terms below this (log-odds) are reported together


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_head(d, positive):
    """Fit the confidence head on train and apply it to the sealed and validation cases.

    Returns (fitted, sealed_ids, sealed_p, val_p, val_y, meta); p = P(positive), val_y = 1 for positive."""
    split = {k: [] for k in ("train", "val", "sealed")}
    for cid, s in d.split.items():
        if s in split:
            split[s].append(Case(cid, d.values[cid], d.labels[cid]))
    cfg = ConfidenceHeadConfig(method="edge_conditioned_l1", positive_class=positive)
    fitted = select_confidence_head(split["train"], split["val"], d.graph, graph_feature_names(d.graph), cfg)
    _, p = evaluate_confidence_head(fitted, split["sealed"], d.graph)
    _, pv = evaluate_confidence_head(fitted, split["val"], d.graph)
    meta = {"selected_c": fitted.selected_c, "val_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                                                              for k, v in (fitted.validation_metrics or {}).items()}}
    return (fitted, [c.id for c in split["sealed"]], np.asarray(p, dtype=float), np.asarray(pv, dtype=float),
            np.asarray([c.label == positive for c in split["val"]], dtype=int), meta)


def platt_on_val(val_p, val_y):
    """Fit p' = sigmoid(a * logit(p) + b) on validation. Returns (a, b, meta)."""
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(_logit(val_p).reshape(-1, 1), val_y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    after = platt(val_p, a, b)
    meta = {"a": round(a, 4), "b": round(b, 4), "fit_on": "val", "n_val": int(len(val_y)), "n_val_pos": int(val_y.sum()),
            "val_logloss_before": round(float(log_loss(val_y, np.clip(val_p, EPS, 1 - EPS))), 4),
            "val_logloss_after": round(float(log_loss(val_y, after)), 4),
            "val_mean_p_before": round(float(val_p.mean()), 4), "val_mean_p_after": round(float(after.mean()), 4),
            "val_pos_rate": round(float(val_y.mean()), 4)}
    return a, b, meta


def platt(p, a, b):
    return _sigmoid(a * _logit(np.asarray(p, dtype=float)) + b)


class HeadTerms:
    """The Platt-scaled head written as log-odds = route baseline + one term per input.

    `d`: DeliveredProgram; `fitted`: head of fit_head; `a`, `b`: Platt map."""

    def __init__(self, d, fitted, positive, a, b):
        scaler, lr = fitted.estimator.named_steps["standardscaler"], fitted.estimator.named_steps["logisticregression"]
        classes = list(lr.classes_)
        sign = 1.0 if classes.index(positive if positive in classes else 1) == 1 else -1.0
        self.weights = sign * lr.coef_[0] / scaler.scale_
        self.intercept = sign * float(lr.intercept_[0]) - float((self.weights * scaler.mean_).sum())
        self.encoder = fitted.encoder
        self.names = list(self.encoder.feature_names)
        self.medians = np.asarray(self.encoder.medians, dtype=float)
        self.d, self.positive, self.a, self.b = d, positive, a, b

    def text(self, cid: str, p: float) -> str:
        """The terms of case `cid`, largest first; `p` is its Platt-scaled probability."""
        d, a, n, w, med = self.d, self.a, len(self.names), self.weights, self.medians
        feats = d.values[cid]
        x = self.encoder.transform([Case(cid, feats, d.labels[cid])], d.graph)[0]      # values, missing flags, route one-hot
        value = (x[:n] - med) * w[:n]
        missing = x[n:2 * n] * w[n:2 * n]
        route = self.intercept + float((w[:n] * med).sum()) + float((x[2 * n:] * w[2 * n:]).sum())
        logit = route + float(value.sum()) + float(missing.sum())
        cap = np.log(1 / EPS - 1)
        total = a * float(np.clip(logit, -cap, cap)) + self.b
        if abs(_sigmoid(total) - p) > 1e-6:
            raise ValueError(f"{cid}: the terms give {_sigmoid(total):.6f}, System 1 gives {p:.6f}")
        terms = []
        for i, name in enumerate(self.names):
            if abs(a * value[i]) > 1e-9:
                terms.append((a * value[i], f"{a * w[i]:+.3g} x ({name} = {_fmt(float(x[i]))} minus training median {_fmt(float(med[i]))})"))
            if abs(a * missing[i]) > 1e-9:
                why = "is MISSING" if feats.get(name) is None else "has no numeric value"
                terms.append((a * missing[i], f"{a * w[n + i]:+.3g} x 1 ({name} {why})"))
        terms.sort(key=lambda t: -abs(t[0]))
        small = [v for v, _ in terms if abs(v) < SMALL_TERM]
        L = [f"How the model arrived at this number (a logistic model over the graph inputs; units are log-odds of {self.positive}, rounded). "
             "It starts from the baseline of this patient's route and adds one term for every input that differs from its training "
             "median or is MISSING; inputs without a line add nothing.",
             f"  baseline of this route = {a * route + self.b:+.2f}  (a patient on this route with every input at its training median and none MISSING)"]
        L += [f"  {txt}  =  {v:+.2f}" for v, txt in terms if abs(v) >= SMALL_TERM]
        if small:
            L.append(f"  {len(small)} more input(s) with terms below {SMALL_TERM} each, together {sum(small):+.2f}")
        if not terms:
            L.append("  no input of this patient differs from its training median or is MISSING, so nothing is added")
        if abs(logit) > cap:
            L.append("  (the model caps the input-based log-odds before its final rescaling; the sum below is after the cap)")
        L.append(f"  sum = {total:+.2f}, so P({self.positive}) = 1 / (1 + exp(-sum)) = {p:.2f}")
        return "\n".join(L) + "\n"


def boot_delta(y, a, b, patients, n=5000):
    """AUROC and AUPRC of `a` minus those of `b`, with 95% intervals from `n` resamples of the patients."""
    y, a, b = np.asarray(y, bool), np.asarray(a), np.asarray(b)
    ids, index = np.unique(np.asarray(patients), return_inverse=True)

    def delta(w=None):
        return [f(y, a, sample_weight=w) - f(y, b, sample_weight=w) for f in (roc_auc_score, average_precision_score)]

    draws = []
    for seed in range(n):
        w = np.bincount(resample(np.arange(len(ids)), random_state=seed), minlength=len(ids))[index]
        if w[y].any() and w[~y].any():
            draws.append(delta(w))
    out = {}
    for name, d, ci in zip(("d_auroc", "d_auprc"), delta(), np.percentile(draws, [2.5, 97.5], axis=0).T):
        out[name], out[f"{name}_ci95"] = round(float(d), 4), [round(float(x), 4) for x in ci]
    return out
