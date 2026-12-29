"""The sealed cases a System 2 run reads: all, or a subsample."""
from __future__ import annotations

import random
from pathlib import Path

import polars as pl

from harness.dataset.loader import read_cases
from harness.utils.types import positive_of


def sealed_cases(cfg) -> pl.DataFrame:
    """Sealed rows of the dataset, under the split System 1 uses."""
    return read_cases(cfg.cohort.dataset_dir, cfg).filter(pl.col("split") == "sealed").sort("case_id")


def features_of(dataset_dir, ids: list[str]) -> pl.DataFrame:
    """Event rows of the given cases."""
    return (pl.read_parquet(Path(dataset_dir) / "features.parquet").with_columns(pl.col("case_id").cast(pl.String))
            .filter(pl.col("case_id").is_in(ids)))


def sealed_subsample(ids: list[str], labels: dict, decisions: list[str], limit: int = 0, seed: int = 0) -> list[str]:
    """limit 0: all ids. Otherwise `limit` ids: for a binary task up to limit/2 positives, the rest negatives; else a random subset.

    System 2 alone and guided System 2 read the same cases for the same arguments."""
    if limit and len(decisions) == 2:
        pos = positive_of(decisions)
        rng = random.Random(seed)
        p_ids = sorted(c for c in ids if labels[c] == pos); n_ids = sorted(c for c in ids if labels[c] != pos)
        rng.shuffle(p_ids); rng.shuffle(n_ids)
        p_ids = p_ids[:limit // 2]
        return sorted(p_ids + n_ids[:limit - len(p_ids)])
    if limit:
        ids = list(ids)
        rng = random.Random(seed); rng.shuffle(ids)
        return sorted(ids[:limit])
    return list(ids)
