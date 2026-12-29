"""Datasets of the CSV-defined tasks (ami, celiac, vancomycin, heparin).

Inclusion, t0 and label come from the MIMIC-IV CSVs (`csv_cohorts.py`), events from the MEDS database (`meds_events.py`).

    python -m harness.dataset.data_adaptors.mimic.csv_cohort_dataset --config <config> --out <dataset dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from harness.dataset.data_adaptors.mimic import csv_cohorts, meds_events


def cohort_cases(cfg, with_native: bool = False):
    """Cases as patient_id, case_id, t0, label, split; labels outside cfg.cohort.decisions are dropped.

    case_id is hadm_id for the diagnosis tasks and subject_id for the treatment tasks. `with_native` also returns
    the database's own 80:10:10 split as {patient_id: split}; `_assign_split` re-splits its train + tuning part.
    """
    df = csv_cohorts._extract_cohort(cfg)
    df = df.filter(pl.col("label").is_in(cfg.cohort.decisions))
    native = {str(s): v for s, v in zip(df["subject_id"].to_list(), df["db_split"].to_list())
              if v is not None}
    df = csv_cohorts._assign_split(df, cfg)
    key = "hadm_id" if "hadm_id" in df.columns else "subject_id"
    cases = df.select(
        pl.col("subject_id").cast(pl.String).alias("patient_id"),
        pl.col(key).cast(pl.String).alias("case_id"),
        pl.col("prediction_time").alias("t0"),
        pl.col("label"),
        pl.col("split"),
    )
    return (cases, native) if with_native else cases


def build(cfg, out) -> Path:
    cases = cohort_cases(cfg)
    drop_icd = csv_cohorts.label_equivalent_icd(cfg)
    path = meds_events.write_dataset(out, cases=cases, meds_db=cfg.cohort.meds_db,
                                     obs_window_h=cfg.cohort.obs_window_h, label_name=cfg.name, drop_icd=drop_icd)
    return path


def _main(argv=None):
    from harness.utils.config import load_config
    ap = argparse.ArgumentParser(description="MIMIC-IV CSV cohort + MEDS events → dataset")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    build(load_config(a.config), a.out)


if __name__ == "__main__":
    _main()
