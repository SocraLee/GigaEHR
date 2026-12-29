"""One-year new-diagnosis tasks on MIMIC-IV 3.1, modelled on the new-diagnosis tasks of EHRSHOT.

t0 is one second after a hospital discharge, so the codes of that admission are inputs (EHRSHOT predicts at 23:59 of
the discharge day); there is no observation window after t0. The question is whether the patient is newly diagnosed
with the disease within 365 days.

Cohort rules:
  1. no label code at the index admission or an earlier one
  2. another admission starts within 365 days; MIMIC-IV has no outpatient records, so patients who do not return are
     left out
  3. no sign before t0 that the disease is already treated (`treated_*` in DX; none for some diseases)
  4. positive if an admission starting within 365 days carries a label code; the ICD prefixes follow EHRSHOT's
     SNOMED roots
  5. at most --max-per-patient discharges per patient, sampled with a seed, in every split
  6. discharges are dropped if an event of a later admission is stamped at or before t0
  7. outside sealed, all positives are kept with at most --neg-ratio negatives per positive

    python -m harness.dataset.data_adaptors.mimic.prognosis --config <config> \
        --out <dataset dir> [--cohort-only] \
        [--neg-ratio 4] [--max-per-patient 3] [--threads 16]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from datetime import timedelta
from pathlib import Path

import meds_reader
import polars as pl

from harness.dataset.data_adaptors.mimic import csv_cohorts, meds_events
from harness.dataset.data_engine import CACHE

WINDOW = timedelta(days=365)
T0_EPS = timedelta(seconds=1)
_ANTIHTN = re.compile(r"lisinopril|amlodipine|metoprolol|losartan|hydrochlorothiazide|valsartan|carvedilol|atenolol|"
                      r"enalapril|nifedipine|diltiazem|hydralazine|clonidine|labetalol", re.I)
# icd10 / icd9: label code prefixes without dots; treated_*: drug pattern and code prefixes for rule 3
DX = {
    "hyperlipidemia": {"icd10": ("E780", "E781", "E782", "E783", "E784", "E785"), "icd9": ("2720", "2721", "2722", "2723", "2724"),
                       "treated_med": re.compile(r"statin", re.I), "treated_icd10": (), "treated_icd9": (),
                       "title": "hyperlipidemia"},
    "acutemi":        {"icd10": ("I21", "I22"), "icd9": ("410",),
                       "treated_med": None, "treated_icd10": (), "treated_icd9": (), "title": "acute myocardial infarction"},
    "pancan":         {"icd10": ("C25",), "icd9": ("157",),
                       "treated_med": None, "treated_icd10": (), "treated_icd9": (), "title": "pancreatic cancer"},
    "hypertension":   {"icd10": ("I10",), "icd9": ("401",),
                       "treated_med": _ANTIHTN, "treated_icd10": ("I11", "I12", "I13", "I15", "I16"),
                       "treated_icd9": ("402", "403", "404", "405"), "title": "essential hypertension"},
    "celiac":         {"icd10": ("K900",), "icd9": ("5790",),
                       "treated_med": None, "treated_icd10": (), "treated_icd9": (), "title": "celiac disease"},
    "lupus":          {"icd10": ("M32",), "icd9": ("7100",),
                       "treated_med": re.compile(r"hydroxychloroquine", re.I), "treated_icd10": (), "treated_icd9": (),
                       "title": "systemic lupus erythematosus"},
}
NAMES = list(DX)
SCHEMA = {"subject_id": pl.Int64, "hadm_id": pl.Int64, "disease": pl.Utf8, "discharge_time": pl.Datetime("us"),
          "dx_stamp_max": pl.Datetime("us"), "label": pl.Int8, "returner": pl.Int8, "treated": pl.Int8,
          "future_leak": pl.Int8, "n_later": pl.Int32, "days_to_dx": pl.Int32}


def spec_for(disease: str) -> dict:
    d = disease.lower()
    for k in NAMES:
        if d == k or d.endswith("_" + k) or d.startswith(k):
            return DX[k] | {"key": k}
    raise ValueError(f"unsupported disease {disease!r}; supported: {NAMES}")


def _matches(p: list, icd10: tuple, icd9: tuple) -> bool:
    return len(p) >= 4 and ((p[2] == "10" and p[3].startswith(icd10)) or (p[2] == "9" and p[3].startswith(icd9)))


# one row per (discharge, disease) that passes rule 1, columns as in SCHEMA
def _scan(subjects):
    rows = []
    for s in subjects:
        adm, dis, first_ev, dx_stamp = {}, {}, {}, {}
        target = collections.defaultdict(set)              # disease -> hadm_ids with a label code
        evidence = {k: None for k in NAMES}                # disease -> earliest sign of treatment
        for e in s.events:
            h, c, t = e.hadm_id, e.code, e.time
            if h is not None and t is not None and (h not in first_ev or t < first_ev[h]):
                first_ev[h] = t
            if c.startswith("HOSPITAL_ADMISSION") and h is not None:
                adm[h] = t
            elif c.startswith("HOSPITAL_DISCHARGE") and h is not None:
                dis[h] = t
            elif c.startswith("DIAGNOSIS//ICD//"):
                if h is None:
                    continue
                if t is not None and (h not in dx_stamp or t > dx_stamp[h]):
                    dx_stamp[h] = t
                p = c.split("//")
                for k, sp in DX.items():
                    if _matches(p, sp["icd10"], sp["icd9"]):
                        target[k].add(h)
                    if sp["treated_icd10"] and _matches(p, sp["treated_icd10"], sp["treated_icd9"]) and t is not None:
                        if evidence[k] is None or t < evidence[k]:
                            evidence[k] = t
            elif c.startswith("MEDICATION//") and t is not None:
                for k, sp in DX.items():
                    rx = sp["treated_med"]
                    if rx is not None and rx.search(c) and (evidence[k] is None or t < evidence[k]):
                        evidence[k] = t
        if not adm:
            continue
        order = sorted((dis[h], h) for h in adm if h in dis)          # by discharge
        for k in NAMES:
            seen = False
            for t_dis, h in order:
                if h in target[k]:
                    seen = True
                    continue
                if seen:
                    continue                                   # rule 1
                t0 = t_dis + T0_EPS
                later = [(adm[h2], h2) for h2 in adm if t_dis < adm[h2] <= t_dis + WINDOW]
                dx_later = [t for t, h2 in later if h2 in target[k]]
                leak = any(first_ev.get(h2) is not None and first_ev[h2] <= t0 for _, h2 in later)
                ev = evidence[k]
                rows.append((int(s.subject_id), int(h), k, t_dis, dx_stamp.get(h), 1 if dx_later else 0,
                             1 if later else 0, 1 if (ev is not None and ev < t0) else 0, 1 if leak else 0,
                             len(later), (min(dx_later) - t_dis).days if dx_later else None))
    return rows


def scan_all(meds_db: str, num_threads: int = 16, force: bool = False) -> pl.DataFrame:
    """Rows of `_scan` for all subjects and diseases; cached in CACHE by database path and disease table."""
    key = json.dumps([str(meds_db), str(WINDOW), DX], default=lambda pattern: pattern.pattern)
    cache = CACHE / f"cohort_newdx_{hashlib.sha256(key.encode()).hexdigest()[:12]}.parquet"
    if cache.exists() and not force:
        return pl.read_parquet(cache)
    db = meds_reader.SubjectDatabase(meds_db, num_threads=num_threads)
    try:
        rows = [r for chunk in db.map(_scan) for r in chunk]
    finally:
        db.terminate()
    df = pl.DataFrame(rows, schema=SCHEMA, orient="row").sort(["disease", "subject_id", "discharge_time", "hadm_id"])
    CACHE.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache)
    return df


def _cap_per_patient(df: pl.DataFrame, cap: int | None, seed: int) -> pl.DataFrame:
    if not cap:
        return df
    rng = random.Random(seed)
    keep = []
    for sid, sub in sorted(df.group_by("subject_id"), key=lambda kv: kv[0]):
        hadms = sorted(sub["hadm_id"].to_list())
        keep.extend((sid[0] if isinstance(sid, tuple) else sid, h) for h in (rng.sample(hadms, cap) if len(hadms) > cap else hadms))
    kdf = pl.DataFrame({"subject_id": [k[0] for k in keep], "hadm_id": [k[1] for k in keep]},
                       schema={"subject_id": pl.Int64, "hadm_id": pl.Int64})
    return df.join(kdf, on=["subject_id", "hadm_id"], how="semi")


def _cap_neg(df: pl.DataFrame, ratio: float | None, seed: int) -> pl.DataFrame:
    """Subsample the negatives outside sealed to at most `ratio` x positives (None = all)."""
    if ratio is None:
        return df
    pool = df.filter(pl.col("db_split") != "sealed")
    pos, neg = pool.filter(pl.col("label") == 1), pool.filter(pl.col("label") != 1)
    cap = int(round(ratio * pos.height))
    if neg.height <= cap:
        return df
    keys = sorted(zip(neg["subject_id"].to_list(), neg["hadm_id"].to_list()))
    rng = random.Random(seed)
    rng.shuffle(keys)
    kdf = pl.DataFrame({"subject_id": [k[0] for k in keys[:cap]], "hadm_id": [k[1] for k in keys[:cap]]},
                       schema={"subject_id": pl.Int64, "hadm_id": pl.Int64})
    return pl.concat([df.filter(pl.col("db_split") == "sealed"), pos, neg.join(kdf, on=["subject_id", "hadm_id"], how="semi")])


def cohort_cases(cfg, neg_ratio: float | None = 4.0, max_per_patient: int | None = 3, num_threads: int = 16):
    """(cases, native split, funnel).

    cases: patient_id, case_id (= hadm_id), t0, label (negative / positive), split; native split: {patient_id: split of
    the database}; funnel: number of discharges and positives after each cohort rule.
    """
    spec = spec_for(cfg.cohort.disease)
    allrows = scan_all(cfg.cohort.meds_db, num_threads=num_threads)
    df = allrows.filter(pl.col("disease") == spec["key"])
    funnel = {"index_discharges_new": df.height, "positives_new": int(df["label"].sum())}
    df = df.filter(pl.col("returner") == 1)
    funnel["after_returner"] = df.height; funnel["positives_after_returner"] = int(df["label"].sum())
    df = df.filter(pl.col("treated") == 0)
    funnel["after_untreated"] = df.height; funnel["positives_after_untreated"] = int(df["label"].sum())
    df = df.filter(pl.col("future_leak") == 0)
    funnel["after_future_leak"] = df.height; funnel["positives_after_future_leak"] = int(df["label"].sum())
    dbsplit = csv_cohorts._db_split(cfg)
    df = (df.with_columns(pl.col("subject_id").replace_strict(dbsplit, default=None).alias("db_split"))
            .filter(pl.col("db_split").is_not_null()))
    df = _cap_per_patient(df, max_per_patient, cfg.split.seed)
    funnel["after_patient_cap"] = df.height; funnel["positives_after_patient_cap"] = int(df["label"].sum())
    df = _cap_neg(df, neg_ratio, cfg.split.seed).sort(["subject_id", "discharge_time", "hadm_id"])
    funnel["after_neg_ratio"] = df.height; funnel["positives_after_neg_ratio"] = int(df["label"].sum())
    df = df.with_columns(pl.when(pl.col("label") == 1).then(pl.lit("positive")).otherwise(pl.lit("negative")).alias("label"))
    native = {str(s): v for s, v in zip(df["subject_id"].to_list(), df["db_split"].to_list())}
    df = csv_cohorts._assign_split(df, cfg)
    cases = df.select(
        pl.col("subject_id").cast(pl.String).alias("patient_id"),
        pl.col("hadm_id").cast(pl.String).alias("case_id"),
        (pl.col("discharge_time") + T0_EPS).alias("t0"),
        pl.col("label"), pl.col("split"),
    )
    return cases, native, funnel


def split_summary(cases: pl.DataFrame, native: dict) -> dict:
    def counts(frame, col):
        out = {}
        for sp in ("train", "val", "sealed"):
            sub = frame.filter(pl.col(col) == sp)
            out[sp] = {"n": sub.height, "positive": sub.filter(pl.col("label") == "positive").height,
                       "patients": sub["patient_id"].n_unique()}
        return out
    nat = cases.with_columns(pl.col("patient_id").replace_strict(native, default=None).alias("native"))
    return {"n_cases": cases.height, "n_patients": cases["patient_id"].n_unique(),
            "split": counts(cases, "split"), "native_split": counts(nat, "native")}


def build(cfg, out, neg_ratio: float | None = 4.0, max_per_patient: int | None = 3,
          num_threads: int = 16) -> Path:
    cases, native, funnel = cohort_cases(cfg, neg_ratio, max_per_patient, num_threads)
    spec = spec_for(cfg.cohort.disease)
    if cfg.cohort.obs_window_h:
        raise ValueError("prognosis contract has no forward window: obs_window_h must be 0")
    path = meds_events.write_dataset(out, cases=cases, meds_db=cfg.cohort.meds_db, obs_window_h=0,
                                     label_name=cfg.name, drop_icd=())
    (Path(out) / "cohort_meta.json").write_text(json.dumps({
        "task": cfg.name, "disease": spec["key"], "title": spec["title"],
        "source": "prognosis (EHRSHOT-style new diagnosis within 365 d of discharge; cohort + events from MEDS 3.1)",
        "setting": "prognosis: t0 = discharge + 1 s, all history <= t0 visible, no forward window; label = NEW diagnosis "
                   "at a later admission starting within 365 d",
        "label_icd10_prefixes": list(spec["icd10"]), "label_icd9_prefixes": list(spec["icd9"]),
        "treated_evidence": {"medication_regex": spec["treated_med"].pattern if spec["treated_med"] else None,
                             "icd10_prefixes": list(spec["treated_icd10"]), "icd9_prefixes": list(spec["treated_icd9"])},
        "rules": ["1 new (no target code at or before the index discharge)",
                  "2 returner (another admission within 365 d)",
                  "3 untreated (no treated-evidence before t0)",
                  "4 label = later admission within 365 d carries the code",
                  f"5 max {max_per_patient} index discharges per patient (seed {cfg.split.seed})",
                  "6 future-admission events stamped <= t0 -> row dropped",
                  f"7 positive-first NEG cap {neg_ratio} x POS on train+tuning (sealed whole)"],
        "at_risk_entry": False, "obs_window_h": 0, "t0_epsilon_s": 1, "neg_ratio": neg_ratio,
        "max_per_patient": max_per_patient, "split_seed": cfg.split.seed, "funnel": funnel,
        "cohort_hash": cfg.cohort_hash(), "config_hash": cfg.config_hash(),
        **split_summary(cases, native)}, indent=2, default=str))
    return path


def _main(argv=None):
    from harness.utils.config import load_config
    ap = argparse.ArgumentParser(description="MIMIC-IV 3.1 MEDS → EHRSHOT-style new-diagnosis (prognosis) dataset")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cohort-only", action="store_true", help="scan + split, print the funnel and split summary")
    ap.add_argument("--neg-ratio", type=float, default=4.0)
    ap.add_argument("--max-per-patient", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cohort_only:
        cases, native, funnel = cohort_cases(cfg, a.neg_ratio, a.max_per_patient, a.threads)
        print(json.dumps({"task": cfg.name, "neg_ratio": a.neg_ratio, "max_per_patient": a.max_per_patient,
                          "funnel": funnel, **split_summary(cases, native)}, indent=2))
        return
    build(cfg, a.out, neg_ratio=a.neg_ratio, max_per_patient=a.max_per_patient,
          num_threads=a.threads)


if __name__ == "__main__":
    _main()
