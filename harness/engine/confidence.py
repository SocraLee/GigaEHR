"""Probability heads and performance reports for a fixed decision graph.

Heads are fitted on train; C is selected by validation AUROC.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness.engine.ir import DecisionGraph
from harness.utils.types import positive_of


ConfidenceHeadMethod = Literal["l1", "edge_conditioned_l1"]
DEFAULT_C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def terminal_edge(graph: DecisionGraph, case) -> str:
    """Last edge of the case's path as "source->target"; the node id if the path has one node."""
    _decision, path = graph.decide(case.features)
    return f"{path[-2]}->{path[-1]}" if len(path) > 1 else path[-1]


def graph_feature_names(graph: DecisionGraph) -> list[str]:
    """Sorted names of the features the graph reads."""
    return sorted(graph.feature_refs())


@dataclass(frozen=True)
class ConfidenceHeadConfig:
    """Settings of a confidence head."""

    method: ConfidenceHeadMethod
    positive_class: str | None = None    # label for binary metrics; None = macro metrics over all classes
    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    class_weight: str | dict | None = "balanced"
    random_state: int = 0
    max_iter: int = 20000
    tol: float = 1e-4

    def __post_init__(self) -> None:
        if self.method not in ("l1", "edge_conditioned_l1"):
            raise ValueError(f"unsupported confidence-head method: {self.method!r}")
        if self.positive_class == "":
            raise ValueError("positive_class must be non-empty when provided")
        if not self.c_grid or any(value <= 0 for value in self.c_grid):
            raise ValueError("c_grid must contain positive values")
        if len(set(self.c_grid)) != len(self.c_grid):
            raise ValueError("c_grid must not contain duplicates")
        if self.tol <= 0:
            raise ValueError("tol must be positive")


@dataclass
class CaseFeatureEncoder:
    """Features imputed with the train median, missing indicators and optional one-hot terminal edge."""

    feature_names: tuple[str, ...]
    include_edge: bool
    medians: np.ndarray | None = None
    edge_names: tuple[str, ...] = ()

    def fit(self, cases: Sequence, graph: DecisionGraph) -> "CaseFeatureEncoder":
        raw = self._raw(cases)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            medians = np.nanmedian(raw, axis=0)
        self.medians = np.where(np.isfinite(medians), medians, 0.0)
        if self.include_edge:
            self.edge_names = tuple(sorted({terminal_edge(graph, case) for case in cases}))
        return self

    def transform(self, cases: Sequence, graph: DecisionGraph) -> np.ndarray:
        if self.medians is None:
            raise RuntimeError("encoder must be fitted before transform")
        raw = self._raw(cases)
        missing = ~np.isfinite(raw)
        columns = [np.where(missing, self.medians, raw), missing.astype(float)]
        if self.include_edge:
            index = {name: position for position, name in enumerate(self.edge_names)}
            # last column: edge not seen in fit
            one_hot = np.zeros((len(cases), len(index) + 1), dtype=float)
            for row, case in enumerate(cases):
                one_hot[row, index.get(terminal_edge(graph, case), len(index))] = 1.0
            columns.append(one_hot)
        return np.concatenate(columns, axis=1)

    def _raw(self, cases: Sequence) -> np.ndarray:
        return np.asarray([
            [
                float(case.features[name])
                if isinstance(case.features.get(name), (int, float, np.number))
                else np.nan
                for name in self.feature_names
            ]
            for case in cases
        ], dtype=float).reshape(len(cases), len(self.feature_names))


@dataclass
class FittedConfidenceHead:
    """Head fitted on train with the selected C."""

    config: ConfidenceHeadConfig
    feature_names: tuple[str, ...]
    extra_feature_names: tuple[str, ...]
    encoder: CaseFeatureEncoder
    estimator: object
    selected_c: float
    validation_trials: tuple[dict, ...]
    validation_metrics: dict
    classes: tuple[str, ...]
    negative_class: str | None

    def predict_probabilities(
        self,
        cases: Sequence,
        graph: DecisionGraph,
        *,
        extra_features=None,
    ) -> np.ndarray:
        """(n_cases, n_classes) probabilities, columns in the order of self.classes."""
        matrix = self.encoder.transform(cases, graph)
        extra = _extra_matrix(
            extra_features, len(cases), len(self.extra_feature_names), "prediction"
        )
        if extra.shape[1]:
            matrix = np.column_stack([matrix, extra])
        raw = self.estimator.predict_proba(matrix)
        index = {label: column for column, label in enumerate(self.estimator.classes_)}
        return np.column_stack([raw[:, index[label]] for label in self.classes])

    def predict_positive(
        self,
        cases: Sequence,
        graph: DecisionGraph,
        *,
        extra_features=None,
    ) -> np.ndarray:
        if self.config.positive_class is None:
            raise ValueError("predict_positive is only available for a binary head")
        probabilities = self.predict_probabilities(
            cases, graph, extra_features=extra_features
        )
        return probabilities[:, self.classes.index(self.config.positive_class)]


def _extra_matrix(values, n_rows: int, expected_columns: int, split: str) -> np.ndarray:
    if values is None:
        matrix = np.empty((n_rows, 0), dtype=float)
    else:
        matrix = np.asarray(values, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
    if matrix.shape != (n_rows, expected_columns):
        raise ValueError(
            f"{split} extra_features has shape {matrix.shape}; "
            f"expected {(n_rows, expected_columns)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{split} extra_features must be finite")
    return matrix


def _labels(
    cases: Sequence, positive_class: str | None
) -> tuple[np.ndarray, tuple[str, ...], str | None]:
    observed = sorted({case.label for case in cases})
    if len(observed) < 2:
        raise ValueError(f"confidence heads require at least two classes; got {observed}")
    if positive_class is not None and (len(observed) != 2 or positive_class not in observed):
        raise ValueError(
            "a binary confidence head requires exactly two observed classes including "
            f"positive_class={positive_class!r}; got {observed}"
        )
    negative = (
        next(label for label in observed if label != positive_class)
        if positive_class is not None else None
    )
    return np.asarray([case.label for case in cases]), tuple(observed), negative


def _model(config: ConfidenceHeadConfig, c_value: float, *, multiclass: bool):
    # L1 is set by l1_ratio in sklearn >= 1.8 and by penalty in older versions
    version = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
    penalty = {"l1_ratio": 1.0} if version >= (1, 8) else {"penalty": "l1"}
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="saga" if multiclass else "liblinear",
            C=c_value,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            tol=config.tol,
            random_state=config.random_state,
            **penalty,
        ),
    )


def confidence_metrics(
    labels: Sequence[str],
    probability: np.ndarray,
    *,
    positive_class: str,
    negative_class: str,
) -> dict:
    """Binary metrics; probability is that of positive_class."""
    labels = np.asarray(labels)
    probability = np.asarray(probability, dtype=float)
    truth = labels == positive_class
    prediction = np.where(probability >= 0.5, positive_class, negative_class)
    return {
        "n": int(len(labels)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(labels, prediction)),
        "accuracy_at_0_5": float(accuracy_score(labels, prediction)),
        "auroc": float(roc_auc_score(truth, probability)),
        "auprc_positive": float(average_precision_score(truth, probability)),
        "auprc_negative": float(average_precision_score(~truth, 1.0 - probability)),
        "macro_auprc": float(np.mean([
            average_precision_score(truth, probability),
            average_precision_score(~truth, 1.0 - probability),
        ])),
        "brier": float(brier_score_loss(truth, probability)),
        "log_loss": float(log_loss(truth, probability, labels=[False, True])),
    }


def multiclass_confidence_metrics(
    labels: Sequence[str], probability: np.ndarray, *, classes: Sequence[str]
) -> dict:
    """Macro one-vs-rest metrics; probability is (n, n_classes) in the order of classes."""
    labels = np.asarray(labels)
    probability = np.asarray(probability, dtype=float)
    classes = tuple(classes)
    if probability.shape != (len(labels), len(classes)):
        raise ValueError("probability columns must align with classes")
    prediction = np.asarray(classes)[np.argmax(probability, axis=1)]
    aurocs, auprcs = [], []
    one_hot = np.zeros_like(probability)
    for index, label in enumerate(classes):
        target = labels == label
        one_hot[:, index] = target
        if 0 < target.sum() < len(target):
            aurocs.append(float(roc_auc_score(target, probability[:, index])))
            auprcs.append(float(average_precision_score(target, probability[:, index])))
    return {
        "n": int(len(labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "accuracy": float(accuracy_score(labels, prediction)),
        "auroc": float(np.mean(aurocs)) if aurocs else 0.5,
        "macro_auprc": float(np.mean(auprcs)) if auprcs else None,
        "brier": float(np.mean(np.sum((probability - one_hot) ** 2, axis=1))),
        "log_loss": float(log_loss(labels, probability, labels=list(classes))),
    }


def select_confidence_head(
    train_cases: Sequence,
    validation_cases: Sequence,
    graph: DecisionGraph,
    feature_names: Sequence[str],
    config: ConfidenceHeadConfig,
    *,
    train_extra_features=None,
    validation_extra_features=None,
    extra_feature_names: Sequence[str] = (),
) -> FittedConfidenceHead:
    """Fit one head per C on train and return the one with the best validation AUROC (ties: smaller C)."""
    train_cases = list(train_cases)
    validation_cases = list(validation_cases)
    names = tuple(dict.fromkeys(feature_names))
    extra_names = tuple(extra_feature_names)
    train_y, classes, negative = _labels(train_cases, config.positive_class)
    validation_y, validation_classes, validation_negative = _labels(
        validation_cases, config.positive_class
    )
    if validation_classes != classes or validation_negative != negative:
        raise ValueError("train and validation classes differ")

    encoder = CaseFeatureEncoder(
        names, include_edge=config.method == "edge_conditioned_l1"
    ).fit(train_cases, graph)
    train_x = encoder.transform(train_cases, graph)
    validation_x = encoder.transform(validation_cases, graph)
    train_extra = _extra_matrix(
        train_extra_features, len(train_cases), len(extra_names), "train"
    )
    validation_extra = _extra_matrix(
        validation_extra_features, len(validation_cases), len(extra_names), "validation"
    )
    if extra_names:
        train_x = np.column_stack([train_x, train_extra])
        validation_x = np.column_stack([validation_x, validation_extra])

    trials, fitted = [], {}
    for c_value in config.c_grid:
        estimator = _model(config, c_value, multiclass=len(classes) > 2).fit(train_x, train_y)
        raw = estimator.predict_proba(validation_x)
        class_index = {label: column for column, label in enumerate(estimator.classes_)}
        probabilities = np.column_stack([raw[:, class_index[label]] for label in classes])
        if config.positive_class is not None:
            probability = probabilities[:, classes.index(config.positive_class)]
            trial_metrics = confidence_metrics(
                validation_y,
                probability,
                positive_class=config.positive_class,
                negative_class=negative,
            )
        else:
            trial_metrics = multiclass_confidence_metrics(
                validation_y, probabilities, classes=classes
            )
        row = {"C": c_value, **trial_metrics}
        trials.append(row)
        fitted[c_value] = estimator
    best = max(trials, key=lambda row: (row["auroc"], -row["C"]))
    return FittedConfidenceHead(
        config=config,
        feature_names=names,
        extra_feature_names=extra_names,
        encoder=encoder,
        estimator=fitted[best["C"]],
        selected_c=best["C"],
        validation_trials=tuple(trials),
        validation_metrics=dict(best),
        classes=classes,
        negative_class=negative,
    )


def evaluate_confidence_head(
    fitted: FittedConfidenceHead,
    cases: Sequence,
    graph: DecisionGraph,
    *,
    extra_features=None,
) -> tuple[dict, np.ndarray]:
    """(metrics, probabilities) of a fitted head; probabilities are 1-D for a binary head."""
    cases = list(cases)
    probabilities = fitted.predict_probabilities(
        cases, graph, extra_features=extra_features
    )
    labels = [case.label for case in cases]
    if fitted.config.positive_class is not None:
        probability = probabilities[:, fitted.classes.index(fitted.config.positive_class)]
        metrics = confidence_metrics(
            labels,
            probability,
            positive_class=fitted.config.positive_class,
            negative_class=fitted.negative_class,
        )
        return metrics, probability
    metrics = multiclass_confidence_metrics(labels, probabilities, classes=fitted.classes)
    return metrics, probabilities


PURITY_PRIOR = 1          # added to each class count of an edge


def _purity_probabilities(graph, fit_cases, score_cases, classes):
    """(n_score, n_classes) smoothed class rates of the terminal edge, counted on fit_cases.

    A case on an edge not seen in fit_cases gets the overall class rates.
    """
    counts: dict[str, dict[str, int]] = {}
    prior = {c: 0 for c in classes}
    for case in fit_cases:
        edge = terminal_edge(graph, case)
        bucket = counts.setdefault(edge, {c: 0 for c in classes})
        if case.label in bucket:
            bucket[case.label] += 1
            prior[case.label] += 1
    total = sum(prior.values()) or 1
    prior_rate = {c: prior[c] / total for c in classes}
    rows = []
    for case in score_cases:
        edge = terminal_edge(graph, case)
        bucket = counts.get(edge)
        if bucket is None:
            rows.append([prior_rate[c] for c in classes]); continue
        n = sum(bucket.values()) + PURITY_PRIOR * len(classes)
        rows.append([(bucket[c] + PURITY_PRIOR) / n for c in classes])
    return np.asarray(rows, dtype=float)


def ranking_report(graph, train_cases, validation_cases, sealed_cases, decisions,
                   *, method: ConfidenceHeadMethod = "edge_conditioned_l1",
                   c_grid: tuple[float, ...] = DEFAULT_C_GRID) -> dict:
    """Sealed AUROC and AUPRC of two probability readers of a final graph.

    purity: class rate of the terminal edge; head: L1 logistic regression on the features the graph reads,
    by default with the terminal edge. Both are fitted on train. sealed_rank_* is the reader with the
    higher validation AUROC, purity on a tie. Binary tasks use the minority class of train as positive,
    or positive_of when the classes are equal in size; other tasks use macro one-vs-rest. Returns {} without
    validation cases or with one class in sealed.
    """
    decisions = list(decisions)
    train_cases, validation_cases = list(train_cases), list(validation_cases or [])
    sealed_cases = list(sealed_cases)
    if len(decisions) < 2 or not train_cases or not validation_cases or not sealed_cases:
        return {}
    sealed_labels = {case.label for case in sealed_cases}
    if len(sealed_labels) < 2:
        return {}

    positive = None
    if len(decisions) == 2:
        counts = {c: sum(1 for case in train_cases if case.label == c) for c in decisions}
        positive = min(counts, key=counts.get) if len(set(counts.values())) == 2 else positive_of(decisions)
    config = ConfidenceHeadConfig(method=method, positive_class=positive, c_grid=c_grid)
    names = graph_feature_names(graph)

    classes = sorted(decisions)
    purity = _purity_probabilities(graph, train_cases, sealed_cases, classes)
    labels = [case.label for case in sealed_cases]
    if positive is not None:
        negative = next(c for c in classes if c != positive)
        pure = confidence_metrics(labels, purity[:, classes.index(positive)],
                                  positive_class=positive, negative_class=negative)
    else:
        pure = multiclass_confidence_metrics(labels, purity, classes=classes)

    out = {
        "sealed_purity_auroc": round(float(pure["auroc"]), 4),
        "sealed_purity_auprc": round(float(pure["auprc_positive"] if positive else pure["macro_auprc"]), 4),
        "ranking_protocol": "fit:train select:val read:sealed",
        "ranking_metric_class": f"minority:{positive}" if positive else "macro_ovr",
        "ranking_n_features": len(names),
    }
    try:
        fitted = select_confidence_head(train_cases, validation_cases, graph, names, config)
        head, _ = evaluate_confidence_head(fitted, sealed_cases, graph)
    except Exception as exc:
        out["ranking_head_error"] = f"{type(exc).__name__}: {exc}"
        return out
    out.update({
        "sealed_head_auroc": round(float(head["auroc"]), 4),
        "sealed_head_auprc": round(float(head["auprc_positive"] if positive else head["macro_auprc"]), 4),
        "head_method": config.method,
        "head_C": fitted.selected_c,
    })

    # choose the reader on validation
    val_purity = _purity_probabilities(graph, train_cases, validation_cases, classes)
    val_labels = [case.label for case in validation_cases]
    try:
        if positive is not None:
            negative = next(c for c in classes if c != positive)
            purity_val = confidence_metrics(val_labels, val_purity[:, classes.index(positive)],
                                            positive_class=positive, negative_class=negative)["auroc"]
        else:
            purity_val = multiclass_confidence_metrics(val_labels, val_purity, classes=classes)["auroc"]
        head_val = float(fitted.validation_metrics["auroc"])
    except Exception as exc:
        out["ranking_select_error"] = f"{type(exc).__name__}: {exc}"
        return out
    selected = "head" if head_val > purity_val else "purity"
    out.update({
        "ranking_selected": selected,
        "ranking_val_auroc": {"purity": round(float(purity_val), 4), "head": round(head_val, 4)},
        "sealed_rank_auroc": out[f"sealed_{selected}_auroc"],
        "sealed_rank_auprc": out[f"sealed_{selected}_auprc"],
    })
    return out


def graph_performance_report(graph, train_cases, validation_cases, sealed_cases, decisions,
                             *, method: ConfidenceHeadMethod = "edge_conditioned_l1",
                             c_grid: tuple[float, ...] = DEFAULT_C_GRID) -> dict:
    """Final metrics of a graph: balanced accuracy of its decisions, plus everything in ranking_report().

    val_auroc, sealed_auroc and sealed_auprc come from the reader selected on validation.
    """
    validation_cases = list(validation_cases)
    sealed_cases = list(sealed_cases)

    def hard_bacc(cases):
        labels = [case.label for case in cases]
        predictions = [graph.decide(case.features)[0] for case in cases]
        return round(float(balanced_accuracy_score(labels, predictions)), 4)

    out = {
        "val_bacc": hard_bacc(validation_cases),
        "sealed_bacc": hard_bacc(sealed_cases),
    }
    ranking = ranking_report(
        graph, train_cases, validation_cases, sealed_cases, decisions,
        method=method, c_grid=c_grid,
    )
    out.update(ranking)
    selected = ranking.get("ranking_selected")
    if selected:
        out.update({
            "val_auroc": ranking["ranking_val_auroc"][selected],
            "sealed_auroc": ranking["sealed_rank_auroc"],
            "sealed_auprc": ranking["sealed_rank_auprc"],
            "proba_source": f"val_selected_{selected}_train_fit",
        })
    return out
