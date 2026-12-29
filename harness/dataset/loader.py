"""Load and validate a dataset directory.

``cases.parquet``            patient_id, case_id, t0, label, split (train / val / sealed), base features (age, is_female)
``features.parquet``         case_id, feature_name, offset_d, value, kind (observation / action)
``feature_catalog.parquet``  optional; one row per feature_name with title, description, aliases and source

``offset_d`` is t0 minus the event time in days. Actions need offset_d > 0. Observations may have a negative offset
when the task uses an observation window after t0; the adaptor enforces the length of that window.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import polars as pl

from harness.utils.llm import resolve_model
from harness.utils.types import Case
from harness.dataset.data_engine import CACHE, Dataset


CASE_REQUIRED = {"patient_id", "case_id", "t0", "label", "split"}
FEATURE_REQUIRED = {"case_id", "feature_name", "offset_d", "value", "kind"}
SPLITS = {"train", "val", "sealed"}
KINDS = {"observation", "action"}
CATALOG_REQUIRED = {"feature_name", "namespace", "source_code", "title",
                    "description", "aliases", "source_table"}


def _apply_configured_split(cases: pl.DataFrame, cfg) -> pl.DataFrame:
    """Split used for the run: a seeded, label-stratified patient split for ``split.kind=random``,
    otherwise the split stored in ``cases.parquet``."""
    split_cfg = getattr(cfg, "split", None) if cfg is not None else None
    if split_cfg is None or getattr(split_cfg, "kind", "predefined") != "random":
        return cases
    val_frac = float(split_cfg.val_frac)
    sealed_frac = float(split_cfg.sealed_frac)
    if val_frac < 0 or sealed_frac < 0 or val_frac + sealed_frac >= 1:
        raise ValueError("random split requires non-negative fractions summing to < 1")

    rng = random.Random(int(split_cfg.seed))
    assignment: dict[str, str] = {}
    for label in sorted(cases["label"].unique().to_list()):
        patient_ids = sorted(
            cases.filter(pl.col("label") == label)["patient_id"].to_list()
        )
        rng.shuffle(patient_ids)
        n_sealed = int(len(patient_ids) * sealed_frac)
        n_val = int(len(patient_ids) * val_frac)
        for index, patient_id in enumerate(patient_ids):
            assignment[patient_id] = (
                "sealed" if index < n_sealed else
                "val" if index < n_sealed + n_val else
                "train"
            )
    resplit = cases.with_columns(
        pl.col("patient_id").replace_strict(assignment).alias("split")
    )
    if set(resplit["split"].unique()) != SPLITS:
        raise ValueError("configured split produced an empty train, val, or sealed split")
    return resplit


def read_cases(dataset_dir: str | Path, cfg=None) -> pl.DataFrame:
    """``cases.parquet`` with text ids and labels, and the split used for the run (stored split without ``cfg``)."""
    cases = pl.read_parquet(Path(dataset_dir) / "cases.parquet").with_columns(
        pl.col("case_id").cast(pl.String),
        pl.col("patient_id").cast(pl.String),
        pl.col("label").cast(pl.String),
        pl.col("split").cast(pl.String),
    )
    return _apply_configured_split(cases, cfg)


def _hash_frames(cases: pl.DataFrame, features: pl.DataFrame,
                 catalog: pl.DataFrame | None = None) -> str:
    h = hashlib.sha256()
    for frame, columns in (
        (cases, sorted(cases.columns)),
        (features, ["case_id", "feature_name", "offset_d", "value", "kind"]),
    ):
        h.update(frame.select(columns).sort(columns).write_csv().encode())
    if catalog is not None:
        h.update(json.dumps(
            catalog.sort("feature_name").to_dicts(), sort_keys=True, default=str
        ).encode())
    return h.hexdigest()[:16]


def validate_dataset(cases: pl.DataFrame, features: pl.DataFrame) -> None:
    missing_cases = CASE_REQUIRED - set(cases.columns)
    missing_features = FEATURE_REQUIRED - set(features.columns)
    if missing_cases or missing_features:
        raise ValueError(
            f"dataset columns missing: cases={sorted(missing_cases)}, "
            f"features={sorted(missing_features)}"
        )
    if cases.select(pl.col("case_id").is_null().any()).item():
        raise ValueError("case_id may not be null")
    if cases["case_id"].n_unique() != cases.height:
        raise ValueError("cases.parquet must contain exactly one row per case_id")
    if set(cases["split"].unique()) != SPLITS:
        raise ValueError(f"split must contain exactly {sorted(SPLITS)}")
    if set(features["kind"].unique()) - KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")

    unknown = features.join(cases.select("case_id"), on="case_id", how="anti")
    if not unknown.is_empty():
        raise ValueError(f"features contain {unknown['case_id'].n_unique()} unknown case_id values")
    null_core = features.select(
        pl.any_horizontal(
            pl.col("case_id").is_null(),
            pl.col("feature_name").is_null(),
            pl.col("offset_d").is_null(),
            pl.col("value").is_null(),
            pl.col("kind").is_null(),
        ).any()
    ).item()
    if null_core:
        raise ValueError("features.parquet has nulls in required fields")
    if features.filter((pl.col("kind") == "action") & (pl.col("offset_d") <= 0)).height:
        raise ValueError("action events must be strictly before t0 (offset_d > 0)")

    # a patient may have several cases, all in the same split
    patient_splits = cases.group_by("patient_id").agg(pl.col("split").n_unique().alias("n"))
    if patient_splits.filter(pl.col("n") != 1).height:
        raise ValueError("a patient occurs in more than one split")

    # catches only a feature named exactly like a label
    labels = {str(x).strip().lower() for x in cases["label"].unique()}
    names = {str(x).strip().lower() for x in features["feature_name"].unique()}
    overlap = labels & names
    if overlap:
        raise ValueError(f"feature_name directly equals a label: {sorted(overlap)}")


def load_dataset(dataset_dir: str | Path, decisions: list[str] | None = None, cfg=None,
                 recall_pool_fn=None) -> Dataset:
    """Validate the dataset files and return the ``Dataset``.

    ``Case.history`` holds the event streams seen in train or validation, or only the recalled ones when
    ``cohort.raw_pool`` is set; ``Dataset.universe`` holds every stream of every case.
    """
    root = Path(dataset_dir)
    cases_df = read_cases(root)
    events = pl.read_parquet(root / "features.parquet").with_columns(
        pl.col("case_id").cast(pl.String),
        pl.col("feature_name").cast(pl.String),
        pl.col("offset_d").cast(pl.Float64),
        pl.col("value").cast(pl.Float64),
        pl.col("kind").cast(pl.String),
    )
    validate_dataset(cases_df, events)
    catalog_path = root / "feature_catalog.parquet"
    catalog = pl.read_parquet(catalog_path) if catalog_path.is_file() else None
    if catalog is not None:
        missing = CATALOG_REQUIRED - set(catalog.columns)
        if missing:
            raise ValueError(f"feature_catalog columns missing: {sorted(missing)}")
        if catalog["feature_name"].n_unique() != catalog.height:
            raise ValueError("feature_catalog must contain one row per feature_name")
        event_name_set = set(events["feature_name"].unique().to_list())
        catalog_name_set = set(catalog["feature_name"].to_list())
        if catalog_name_set != event_name_set:
            raise ValueError("feature_catalog must cover exactly the feature names of features.parquet")

    if decisions is None:
        decisions = sorted(str(x) for x in cases_df["label"].unique())
    if set(cases_df["label"].unique()) != set(decisions):
        raise ValueError("decisions must exactly match the labels in cases.parquet")
    # hash of the dataset as written; split_hash below covers the split in use
    source_digest = _hash_frames(cases_df, events, catalog)
    cases_df = _apply_configured_split(cases_df, cfg)

    dev_ids = cases_df.filter(pl.col("split").is_in(["train", "val"]))["case_id"].to_list()
    event_names = sorted(
        events.filter(pl.col("case_id").is_in(dev_ids))["feature_name"].unique().to_list()
    )
    train_ids = cases_df.filter(pl.col("split") == "train")["case_id"].to_list()
    train_event_names = sorted(
        events.filter(pl.col("case_id").is_in(train_ids))["feature_name"].unique().to_list()
    )
    # presence streams: absence reads as 0; inferred from train values when the catalog has no semantic_type
    train_events = events.filter(pl.col("case_id").is_in(train_ids))
    if catalog is not None and "semantic_type" in catalog.columns:
        presence_names = set(
            catalog.filter(pl.col("semantic_type") == "binary_presence")["feature_name"].to_list()
        )
    else:
        presence_names = set(
            train_events.group_by("feature_name")
            .agg((pl.col("value") == 1.0).all().alias("is_presence"))
            .filter(pl.col("is_presence"))["feature_name"].to_list()
        )
    requested_base = list(
        getattr(getattr(cfg, "cohort", None), "features", ("age", "is_female"))
        if cfg is not None else ("age", "is_female")
    )
    missing_base = [name for name in requested_base if name not in cases_df.columns]
    if missing_base:
        raise ValueError(f"configured base features missing from cases.parquet: {missing_base}")
    static_names = requested_base
    # a base feature may also exist as an event stream; list the name once
    train_event_names = [name for name in train_event_names if name not in static_names]
    feature_names = static_names + train_event_names

    per_case: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for row in events.iter_rows(named=True):
        # dataset offsets are in days, history offsets in hours
        offset_h = float(row["offset_d"]) * 24.0
        per_case.setdefault(row["case_id"], {}).setdefault(row["feature_name"], []).append(
            (offset_h, float(row["value"]))
        )
    for streams in per_case.values():
        for points in streams.values():
            points.sort(key=lambda p: -p[0])  # chronological; event closest to t0 is last

    history_names = list(event_names)
    recall_summary = []
    core_features = []      # empty here, filled per beam by Dataset.materialize_view
    # raw_pool: keep only the streams returned by recall_pool_fn, ranked on the train cases
    if cfg is not None and getattr(cfg.cohort, "raw_pool", False):
        if recall_pool_fn is None:
            raise ValueError("raw_pool requires an injected recall_pool_fn")
        catalog_hash = "none"
        if catalog is not None:
            catalog_hash = hashlib.sha256(
                json.dumps(catalog.sort("feature_name").to_dicts(), sort_keys=True,
                           default=str).encode()
            ).hexdigest()[:12]
        recall_key = hashlib.sha256(json.dumps({
            "cache_schema": 3,
            "dataset": _hash_frames(cases_df, events, catalog),
            "catalog": catalog_hash,
            "strategies": sorted(cfg.cohort.recall_strategies),
            "top_n": cfg.cohort.context_top_n,
            "min_support": cfg.cohort.context_min_support,
            "prompt_addendum": cfg.cohort.recall_prompt_addendum,
            "data_capabilities": getattr(cfg.cohort, "data_capabilities", {}),
            "model": resolve_model(getattr(cfg, "model", "")),
            "decisions": decisions,
            "label_def": getattr(cfg.cohort, "label_def", ""),
            **({"llm_recall_match": getattr(cfg.cohort, "llm_recall_match", "tfidf")}
               if getattr(cfg.cohort, "llm_recall_match", "tfidf") != "legacy" else {}),
        }, sort_keys=True).encode()).hexdigest()[:16]
        pool_cache = CACHE / f"dataset_pool_{recall_key}.json"
        if pool_cache.is_file():
            cached = json.loads(pool_cache.read_text())
            history_names, recall_summary = cached["kept"], cached["summary"]
        else:
            train = cases_df.filter(pl.col("split") == "train").sort("case_id")
            history_names, recall_summary = recall_pool_fn(
                cfg, per_case, train["case_id"].to_list(), train["label"].to_list(),
                cfg.cohort.recall_strategies, cfg.cohort.context_top_n,
                dev_keys=dev_ids, min_support=cfg.cohort.context_min_support,
            )
            # a recall without a summary is not cached
            if recall_summary:
                CACHE.mkdir(parents=True, exist_ok=True)
                pool_cache.write_text(json.dumps({
                    "kept": history_names, "summary": recall_summary,
                }))
    core_features = [name for name in core_features if name not in static_names]
    base_streams = [name for name in static_names if name in event_names]
    history_names = list(dict.fromkeys([*history_names, *base_streams]))
    history_set = set(history_names)

    by_split: dict[str, list[Case]] = {}
    for split in ("train", "val", "sealed"):
        sub = cases_df.filter(pl.col("split") == split).sort("case_id")
        built: list[Case] = []
        for row in sub.iter_rows(named=True):
            cid = row["case_id"]
            full_history = per_case.get(cid, {})
            history = {name: points for name, points in full_history.items() if name in history_set}
            static: dict[str, float] = {}
            for name in static_names:
                if row.get(name) is not None:
                    static[name] = float(row[name])
            built.append(Case(id=cid, features=static, label=row["label"], history=history))
        by_split[split] = built

    digest = source_digest
    split_hash = hashlib.sha256(
        cases_df.select("patient_id", "split").sort("patient_id").write_csv().encode()
    ).hexdigest()[:16]
    manifest = {
        "dataset_dir": str(root.resolve()),
        "split_source": (
            "configured_random_stratified"
            if cfg is not None and getattr(getattr(cfg, "split", None), "kind", None) == "random"
            else "dataset"
        ),
        "n": {s: len(by_split[s]) for s in by_split},
        "label_dist": {
            s: dict(cases_df.filter(pl.col("split") == s)["label"].value_counts().iter_rows())
            for s in ("train", "val", "sealed")
        },
        "n_event_rows": events.height,
        "n_event_features": len(event_names),
        "feature_broker_vocabulary_fit_splits": ["train", "val"],
        "feature_list_fit_splits": ["train"],
        "n_presence_features": len(presence_names),
        "presence_semantics_source": (
            "feature_catalog" if catalog is not None and "semantic_type" in catalog.columns
            else "train_value_inference"
        ),
        "n_features": len(feature_names),
        "base_features": static_names,
        "dataset_time_unit": "days",
        "engine_history_time_unit": "hours",
        "feature_catalog_present": catalog is not None,
        "feature_catalog_rows": catalog.height if catalog is not None else 0,
        "feature_catalog_description_rows": (
            catalog.filter(pl.col("description").is_not_null()).height if catalog is not None else 0
        ),
        "recall_n": len(history_names),
        "recall_pool": recall_summary,
        "core_features": core_features,
    }
    return Dataset(
        by_split,
        list(by_split["val"]),
        feature_names,
        decisions,
        digest,
        split_hash,
        manifest,
        history_names,
        universe=per_case,
        program_features=list(static_names) if cfg is not None else None,
        presence_features=set(presence_names),
    )
