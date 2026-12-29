"""Copy a diagnosis dataset, drop its planned admissions and apply diagnosis_firewall to the copy.

Used for the AMI task, whose cohort comes from the MIMIC-IV CSVs. The remaining cases keep their t0, label and
split, and the feature vocabulary stays that of the source dataset.

    python -m harness.dataset.data_adaptors.mimic.diagnosis_realign --src-dataset experiments/cache/dataset_v31_ami_dx \
        --task ami-dx-v31-aligned --out-dataset <dir> --disease ami [--exclude-admission-types "T1,T2"]
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl

from harness.dataset.data_adaptors.mimic import diagnosis as M
from harness.dataset.data_adaptors.mimic import diagnosis_firewall as FW

PLANNED = ("SURGICAL SAME DAY ADMISSION", "ELECTIVE")
DATASET_FILES = ("build_meta.json", "cases.parquet", "feature_catalog.parquet", "features.parquet")


def _label_dist(cases: pl.DataFrame) -> dict:
    out = {}
    for sp in ("train", "val", "sealed"):
        sub = cases.filter(pl.col("split") == sp)
        out[sp] = {lab: int(sub.filter(pl.col("label") == lab).height) for lab in sorted(cases["label"].unique().to_list())}
    return out


def realign(src_dataset, out_dataset, task: str, disease: str,
            exclude: tuple = PLANNED, meds_db: str | None = None, threads: int = 16) -> dict:
    sd, od = Path(src_dataset), Path(out_dataset)
    if od.exists():
        raise SystemExit(f"{od} exists — refusing to overwrite")
    od.mkdir(parents=True)
    for f in DATASET_FILES:
        shutil.copy2(sd / f, od / f)
    meta = json.loads((od / "build_meta.json").read_text())
    db = meds_db or meta["meds_db"]

    cases = pl.read_parquet(od / "cases.parquet")
    keys = pl.DataFrame({"subject_id": cases["patient_id"].cast(pl.Int64), "hadm_id": cases["case_id"].cast(pl.Int64)})
    at = M.admission_types(keys, db, num_threads=threads).with_columns(pl.col("hadm_id").cast(pl.Utf8).alias("case_id"))
    cases_at = cases.join(at.select("case_id", "admission_type"), on="case_id", how="left")
    drop = cases_at.filter(pl.col("admission_type").is_in(list(exclude)))
    drop_ids = drop["case_id"].to_list()
    dropped = {"n": drop.height, "by_label": dict(zip(*[c.to_list() for c in drop.group_by("label").len().sort("label")])),
               "by_split": dict(zip(*[c.to_list() for c in drop.group_by("split").len().sort("split")])),
               "by_type": dict(zip(*[c.to_list() for c in drop.group_by("admission_type").len().sort("admission_type")])),
               "missing_admission_type": int(cases_at["admission_type"].is_null().sum())}
    keep_cases = cases.filter(~pl.col("case_id").is_in(drop_ids))
    feats = pl.read_parquet(od / "features.parquet").filter(~pl.col("case_id").is_in(drop_ids))
    catalog = pl.read_parquet(od / "feature_catalog.parquet")
    catalog = catalog.filter(pl.col("feature_name").is_in(feats["feature_name"].unique().to_list()))
    keep_cases.write_parquet(od / "cases.parquet"); feats.write_parquet(od / "features.parquet")
    catalog.write_parquet(od / "feature_catalog.parquet")
    meta.update({"task": task, "n_cases": keep_cases.height, "n_feature_rows": feats.height, "n_features": catalog.height,
                 "label_dist": _label_dist(keep_cases), "drop_icd": meta.get("drop_icd") or []})
    (od / "build_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    src_train = pl.read_parquet(sd / "cases.parquet").filter(pl.col("split") == "train")["patient_id"].to_list()
    fw = FW.apply(od, meds_db=db, num_threads=threads, vocab_train_pids=src_train)
    cm = {"task": task, "disease": disease, "source": f"realigned copy of {sd} by diagnosis_realign",
          "realigned_at": datetime.now().isoformat(timespec="seconds"),
          "exclude_admission_types": list(exclude), "excluded": dropped, "neg_ratio": None,
          "admission_firewall": sorted(FW.RULES), "obs_window_h": meta["obs_window_h"],
          **M.split_summary(keep_cases, None)}
    legacy = {"ami": {"index_itemids": [51003, 51002, 52642], "label_icd10_prefixes": ["I21", "I22"], "label_icd9_prefixes": ["410"]},
              "celiac": {"index_itemids": [50996, 50870], "label_icd10_prefixes": ["K900"], "label_icd9_prefixes": ["5790"]}}
    cm.update({"index_min": None, "index_window_h": meta["obs_window_h"], **legacy.get(disease, {})})
    (od / "cohort_meta.json").write_text(json.dumps(cm, indent=2, default=str))
    print(f"[realign] {task}: dropped {dropped['n']} planned admissions {dropped['by_label']} {dropped['by_split']}; "
          f"cases {cases.height:,} → {keep_cases.height:,}; firewall a/b/c points "
          f"{fw['rule_a']['points_dropped']:,}/{fw['rule_b']['points_dropped']:,}/{fw['rule_c']['points_dropped']:,}")
    return cm


def _main(argv=None):
    ap = argparse.ArgumentParser(description="realign an existing dx dataset to the final cohort rules (copy + filter)")
    ap.add_argument("--src-dataset", required=True)
    ap.add_argument("--out-dataset", required=True)
    ap.add_argument("--task", required=True); ap.add_argument("--disease", required=True)
    ap.add_argument("--exclude-admission-types", default=",".join(PLANNED))
    ap.add_argument("--meds-db", default=None); ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    excl = tuple(t.strip() for t in a.exclude_admission_types.split(",") if t.strip())
    realign(a.src_dataset, a.out_dataset, a.task, a.disease, excl, a.meds_db, a.threads)


if __name__ == "__main__":
    _main()
