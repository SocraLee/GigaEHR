"""Encounter-level diagnosis tasks on MIMIC-IV 3.1, with cohort and events from the MEDS database.

A case is an admission with an index lab in [t0, t0 + label_window_h], t0 = admission time; it is POS if that
admission carries a label ICD code. Diagnosis codes are stamped at discharge, so the admission's own codes are never
inputs. Sealed is the database's held_out split; its train and tuning subjects are pooled and split 1:1.

Options (sampling is seeded; sealed is never subsampled):
  --neg-ratio R                    keep all POS and at most R x POS NEG admissions outside sealed
  --pool-cap N                     keep at most N admissions outside sealed
  --exclude-admission-types T1,T2  drop these admission types from the whole cohort, sealed included
  --no-firewall                    skip diagnosis_firewall

    python -m harness.dataset.data_adaptors.mimic.diagnosis --config experiments/configs/rhabdo_dx_v31_auroc.yaml \
        --out experiments/cache/dataset_v31_rhabdo_dx --neg-ratio 4 \
        --exclude-admission-types "SURGICAL SAME DAY ADMISSION,ELECTIVE" [--cohort-only]
"""
from __future__ import annotations

import argparse
import functools
import json
import random
from datetime import timedelta
from pathlib import Path

import meds_reader
import polars as pl

from harness.dataset.data_adaptors.mimic import csv_cohorts, meds_events
from harness.dataset.data_engine import CACHE

# index: lab itemids that define the cohort; index_min: lowest value that counts, or None;
# icd10 / icd9: label code prefixes without dots; chronic: True removes the label codes from the inputs
DX = {
    "pancreatitis": {"index": [50956], "index_min": None,                       # serum lipase
                     "icd10": ["K85"], "icd9": ["5770"], "chronic": False,
                     "title": "acute pancreatitis"},
    "dka":          {"index": [50931, 52569], "index_min": 250.0,                # serum glucose >= 250 mg/dL
                     "icd10": ["E081", "E091", "E101", "E111", "E131"], "icd9": ["2501"], "chronic": False,
                     "title": "diabetic ketoacidosis"},
    "rhabdo":       {"index": [50910], "index_min": None,                       # creatine kinase
                     "icd10": ["M6282", "T796"], "icd9": ["72888", "9585"], "chronic": False,
                     "title": "rhabdomyolysis"},
    "sbp":          {"index": [52065, 51125], "index_min": None,                # ascitic nucleated cells / PMN %
                     "icd10": ["K652"], "icd9": ["56723"], "chronic": False,
                     "title": "spontaneous bacterial peritonitis"},
    "hyperpara":    {"index": [50965], "index_min": None,                       # intact PTH
                     # also unspecified (E21.3, 252.00) and other (E21.2, 252.08) hyperparathyroidism and
                     # unspecified parathyroid disorder (E21.5); secondary (E21.1, 252.02) excluded
                     "icd10": ["E210", "E212", "E213", "E215"], "icd9": ["25200", "25201", "25208"], "chronic": False,
                     "title": "primary hyperparathyroidism"},
    "apap":         {"index": [50856], "index_min": None,                       # serum acetaminophen level
                     # T39.1X1-4 poisoning; adverse effect (X5) and underdosing (X6) excluded
                     "icd10": ["T391X1", "T391X2", "T391X3", "T391X4"], "icd9": ["9654"], "chronic": False,
                     "title": "acetaminophen poisoning"},
    "dic":          {"index": [51214], "index_min": None,                       # fibrinogen
                     "icd10": ["D65"], "icd9": ["2866"], "chronic": False,
                     "title": "disseminated intravascular coagulation"},
}


def _dx_spec(disease: str) -> dict:
    d = disease.lower()
    spec = next((s for k, s in DX.items() if d.startswith(k)), None)
    if spec is None:
        raise ValueError(f"unsupported cohort {disease!r}; supported: {sorted(DX)}")
    return spec


def label_equivalent_icd(cfg) -> tuple:
    """Label ICD prefixes to remove from the inputs: those of a chronic disease, else ()."""
    spec = _dx_spec(cfg.cohort.disease)
    return tuple(spec["icd10"] + spec["icd9"]) if spec["chronic"] else ()


def _scan_subjects(subjects, index_ids: frozenset, index_min, icd10: tuple, icd9: tuple, window_h: int):
    """[(subject_id, hadm_id, admittime, label)] of the admissions with an index lab, for one share of subjects."""
    W = timedelta(hours=window_h)
    rows = []
    for s in subjects:
        adm = {}                                          # hadm_id -> admittime
        for e in s.events:
            if e.hadm_id is not None and e.code.startswith("HOSPITAL_ADMISSION"):
                adm[e.hadm_id] = e.time
        if not adm:
            continue
        worked, pos = set(), set()
        for e in s.events:
            h = e.hadm_id
            if h is None or h not in adm:
                continue
            c = e.code
            if c.startswith("LAB//"):
                try:
                    it = int(c.split("//")[1])
                except ValueError:
                    continue
                if it not in index_ids:
                    continue
                if index_min is not None and (e.numeric_value is None or e.numeric_value < index_min):
                    continue
                if adm[h] <= e.time <= adm[h] + W:
                    worked.add(h)
            elif c.startswith("DIAGNOSIS//ICD//"):
                p = c.split("//")
                if len(p) >= 4 and ((p[2] == "10" and p[3].startswith(icd10)) or
                                    (p[2] == "9" and p[3].startswith(icd9))):
                    pos.add(h)
        for h in worked:
            rows.append((int(s.subject_id), int(h), adm[h], "POS" if h in pos else "NEG"))
    return rows


def extract_cohort(cfg, num_threads: int = 16) -> pl.DataFrame:
    """subject_id, hadm_id, prediction_time, label, db_split per admission; cached in CACHE by cohort hash."""
    if getattr(cfg.cohort, "year_include", None) or cfg.cohort.year_exclude_bucket:
        raise ValueError("MEDS carries no anchor_year_group: year_include / year_exclude_bucket must be empty")
    cache = CACHE / f"cohort_meds_{cfg.cohort_hash()}.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    spec = _dx_spec(cfg.cohort.disease)
    W = cfg.cohort.label_window_h or 24
    fn = functools.partial(_scan_subjects, index_ids=frozenset(spec["index"]), index_min=spec["index_min"],
                          icd10=tuple(spec["icd10"]), icd9=tuple(spec["icd9"]), window_h=W)
    db = meds_reader.SubjectDatabase(cfg.cohort.meds_db, num_threads=num_threads)
    try:
        rows = [r for chunk in db.map(fn) for r in chunk]
    finally:
        db.terminate()
    dbsplit = csv_cohorts._db_split(cfg)
    df = pl.DataFrame(rows, schema={"subject_id": pl.Int64, "hadm_id": pl.Int64,
                                    "prediction_time": pl.Datetime("us"), "label": pl.Utf8}, orient="row")
    df = (df.with_columns(pl.col("subject_id").replace_strict(dbsplit, default=None).alias("db_split"))
            .filter(pl.col("db_split").is_not_null())
            .sort(["subject_id", "prediction_time", "hadm_id"]))
    CACHE.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache)
    return df


def _cap_pool(df: pl.DataFrame, cap: int | None, seed: int) -> pl.DataFrame:
    """Subsample the admissions outside sealed to `cap` rows (None or 0 = all)."""
    if not cap:
        return df
    pool = df.filter(pl.col("db_split") != "sealed")
    if pool.height <= cap:
        return df
    keys = sorted(zip(pool["subject_id"].to_list(), pool["hadm_id"].to_list()))
    rng = random.Random(seed)
    rng.shuffle(keys)
    keep = pl.DataFrame({"subject_id": [k[0] for k in keys[:cap]], "hadm_id": [k[1] for k in keys[:cap]]},
                        schema={"subject_id": pl.Int64, "hadm_id": pl.Int64})
    return pl.concat([df.filter(pl.col("db_split") == "sealed"), pool.join(keep, on=["subject_id", "hadm_id"])])


def _cap_neg(df: pl.DataFrame, ratio: float | None, seed: int) -> pl.DataFrame:
    """Subsample the NEG admissions outside sealed to at most `ratio` x POS (None = all)."""
    if ratio is None:
        return df
    pool = df.filter(pl.col("db_split") != "sealed")
    pos, neg = pool.filter(pl.col("label") == "POS"), pool.filter(pl.col("label") != "POS")
    cap = int(round(ratio * pos.height))
    if neg.height <= cap:
        return df
    keys = sorted(zip(neg["subject_id"].to_list(), neg["hadm_id"].to_list()))
    rng = random.Random(seed)
    rng.shuffle(keys)
    keep = pl.DataFrame({"subject_id": [k[0] for k in keys[:cap]], "hadm_id": [k[1] for k in keys[:cap]]},
                        schema={"subject_id": pl.Int64, "hadm_id": pl.Int64})
    out = pl.concat([df.filter(pl.col("db_split") == "sealed"), pos, neg.join(keep, on=["subject_id", "hadm_id"])])
    return out.sort(["subject_id", "prediction_time", "hadm_id"])


def _scan_admission_types(subjects, hadms: frozenset):
    """[(subject_id, hadm_id, admission_type)] from the codes HOSPITAL_ADMISSION//<type>//<location>."""
    rows = []
    for s in subjects:
        for e in s.events:
            if e.hadm_id is not None and e.hadm_id in hadms and e.code.startswith("HOSPITAL_ADMISSION"):
                p = e.code.split("//")
                rows.append((int(s.subject_id), int(e.hadm_id), p[1] if len(p) > 1 else ""))
    return rows


def admission_types(df: pl.DataFrame, meds_db: str, num_threads: int = 16) -> pl.DataFrame:
    """subject_id, hadm_id, admission_type for the admissions in df."""
    pids = sorted(set(int(x) for x in df["subject_id"].to_list()))
    hadms = frozenset(int(x) for x in df["hadm_id"].to_list())
    db = meds_reader.SubjectDatabase(meds_db, num_threads=num_threads)
    try:
        sub = db.filter(pids)
        rows = [r for chunk in sub.map(functools.partial(_scan_admission_types, hadms=hadms)) for r in chunk]
    finally:
        db.terminate()
    return pl.DataFrame(rows, schema={"subject_id": pl.Int64, "hadm_id": pl.Int64, "admission_type": pl.Utf8},
                        orient="row").unique(subset=["subject_id", "hadm_id"])


def _exclude_admission_types(df: pl.DataFrame, types: tuple, meds_db: str) -> tuple[pl.DataFrame, dict]:
    """(df without the admission types in `types`, {admission_type: number dropped}); applies to sealed too."""
    if not types:
        return df, {}
    at = admission_types(df, meds_db)
    df = df.join(at, on=["subject_id", "hadm_id"], how="left")
    gone = df.filter(pl.col("admission_type").is_in(list(types)))
    dropped = {k: int(v) for k, v in zip(*[c.to_list() for c in gone.group_by("admission_type").len().sort("admission_type")])}
    return df.filter(~pl.col("admission_type").is_in(list(types))).drop("admission_type"), dropped


def cohort_cases(cfg, with_native: bool = False, pool_cap: int | None = None, neg_ratio: float | None = None,
                 exclude_admission_types: tuple = ()):
    """Cases as patient_id, case_id (= hadm_id), t0, label, split.

    Filters run in the order admission types, neg_ratio, pool_cap. `with_native` also returns the database's own
    80:10:10 split as {patient_id: split}.
    """
    df = extract_cohort(cfg)
    df = df.filter(pl.col("label").is_in(cfg.cohort.decisions))
    df, _ = _exclude_admission_types(df, tuple(exclude_admission_types), cfg.cohort.meds_db)
    df = _cap_neg(df, neg_ratio, cfg.split.seed)
    df = _cap_pool(df, pool_cap, cfg.split.seed)
    native = {str(s): v for s, v in zip(df["subject_id"].to_list(), df["db_split"].to_list()) if v is not None}
    df = csv_cohorts._assign_split(df, cfg)
    cases = df.select(
        pl.col("subject_id").cast(pl.String).alias("patient_id"),
        pl.col("hadm_id").cast(pl.String).alias("case_id"),
        pl.col("prediction_time").alias("t0"),
        pl.col("label"),
        pl.col("split"),
    )
    return (cases, native) if with_native else cases


def split_summary(cases: pl.DataFrame, native: dict | None) -> dict:
    """Cases, positives and patients per split, for the split in use and the database's own (`native_split`)."""
    def counts(frame, col):
        out = {}
        for sp in ("train", "val", "sealed"):
            sub = frame.filter(pl.col(col) == sp)
            out[sp] = {"n": sub.height, "POS": sub.filter(pl.col("label") == "POS").height,
                       "patients": sub["patient_id"].n_unique()}
        return out
    out = {"n_cases": cases.height, "n_patients": cases["patient_id"].n_unique(), "split": counts(cases, "split")}
    if native is not None:
        nat = cases.with_columns(pl.col("patient_id").replace_strict(native, default=None).alias("native"))
        out["native_split"] = counts(nat, "native")
    return out


def build(cfg, out, pool_cap: int | None = None, firewall: bool = True,
          neg_ratio: float | None = None, exclude_admission_types: tuple = ()) -> Path:
    """Write the dataset and cohort_meta.json, then apply diagnosis_firewall unless `firewall` is False."""
    cases, native = cohort_cases(cfg, with_native=True, pool_cap=pool_cap, neg_ratio=neg_ratio,
                                 exclude_admission_types=exclude_admission_types)
    drop_icd = label_equivalent_icd(cfg)
    spec = _dx_spec(cfg.cohort.disease)
    path = meds_events.write_dataset(out, cases=cases, meds_db=cfg.cohort.meds_db,
                                     obs_window_h=cfg.cohort.obs_window_h, label_name=cfg.name, drop_icd=drop_icd)
    (Path(out) / "cohort_meta.json").write_text(json.dumps({
        "task": cfg.name, "disease": cfg.cohort.disease, "source": "diagnosis (cohort + events from MEDS 3.1)",
        "index_itemids": spec["index"], "index_min": spec["index_min"], "index_window_h": cfg.cohort.label_window_h,
        "obs_window_h": cfg.cohort.obs_window_h, "label_icd10_prefixes": spec["icd10"], "label_icd9_prefixes": spec["icd9"],
        "drop_icd": list(drop_icd), "pool_cap": pool_cap, "neg_ratio": neg_ratio,
        "exclude_admission_types": list(exclude_admission_types), "split_seed": cfg.split.seed,
        "admission_firewall": firewall,
        "cohort_hash": cfg.cohort_hash(), "config_hash": cfg.config_hash(),
        **split_summary(cases, native)}, indent=2, default=str))
    if firewall:
        from harness.dataset.data_adaptors.mimic import diagnosis_firewall
        diagnosis_firewall.apply(path, meds_db=cfg.cohort.meds_db)
    return path


def _main(argv=None):
    from harness.utils.config import load_config
    ap = argparse.ArgumentParser(description="MIMIC-IV 3.1 MEDS cohort + events → dataset (instant diagnosis tasks)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cohort-only", action="store_true",
                    help="extract + split the cohort and print the split summary; build nothing")
    ap.add_argument("--pool-cap", type=int, default=None,
                    help="cap the train+tuning admissions at N (seeded); sealed stays whole")
    ap.add_argument("--neg-ratio", type=float, default=None,
                    help="positive-first pool: keep every train+tuning POS, subsample NEG to R x POS (seeded); sealed whole")
    ap.add_argument("--exclude-admission-types", default="",
                    help="comma-separated MIMIC admission_type values dropped from the whole cohort (sealed included)")
    ap.add_argument("--no-firewall", action="store_true",
                    help="skip the admission firewall post-filter (diagnosis_firewall)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    excl = tuple(t.strip() for t in a.exclude_admission_types.split(",") if t.strip())
    if a.cohort_only:
        cases, native = cohort_cases(cfg, with_native=True, pool_cap=a.pool_cap, neg_ratio=a.neg_ratio,
                                     exclude_admission_types=excl)
        print(json.dumps({"task": cfg.name, "pool_cap": a.pool_cap, "neg_ratio": a.neg_ratio,
                          "exclude_admission_types": list(excl), **split_summary(cases, native)}, indent=2))
        return
    build(cfg, a.out, pool_cap=a.pool_cap, firewall=not a.no_firewall,
          neg_ratio=a.neg_ratio, exclude_admission_types=excl)


if __name__ == "__main__":
    _main()
