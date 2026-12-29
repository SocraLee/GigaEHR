"""EHRSHOT benchmark -> dataset.

One case per label row (subject_id, prediction_time). Train and validation are EHRSHOT's k-shot samples
(benchmark/<task>/all_shots_data.json) for one (k, replicate), or its whole train and tuning splits for k = full;
sealed is the whole held-out split. All tasks are binary, as in EHRSHOT: a lab_* case is positive for any abnormal
severity (integer_value 1 mild, 2 moderate, 3 severe; 0 normal), a chexpert case by the bit of one finding in
integer_value, and the other tasks use boolean_value.

A text-valued code with 2 to 12 distinct values becomes 0/1 features "<concept> = <value>" from its latest
observation (missing if the code was never observed); other text values are dropped.

Data under $GIGAEHR_EHRSHOT_DIR (default data/ehrshot): OMOP-MEDS events, MEDS labels and subject splits,
EHRSHOT_ASSETS.zip, and concept names in ehr_code_names.parquet.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import polars as pl

EHRSHOT = Path(os.path.expanduser(os.environ.get("GIGAEHR_EHRSHOT_DIR", "data/ehrshot")))
OMOP = EHRSHOT / "omop_meds" / "meds_parquet_omop_ehrshot"
BASE = EHRSHOT / "EHRSHOT_MEDS"
ASSETS_ZIP = EHRSHOT / "EHRSHOT_ASSETS.zip"

_OBS, _ACT = "observation", "action"
_TABLE_MAP = {
    "measurement":          ("lab",         _OBS, "numeric"),
    "observation":          ("observation", _OBS, "numeric"),
    "condition_occurrence": ("condition",   _OBS, "binary_presence"),
    "condition":            ("condition",   _OBS, "binary_presence"),
    "visit_occurrence":     ("visit",       _OBS, "binary_presence"),
    "visit":                ("visit",       _OBS, "binary_presence"),
    "visit_detail":         ("visit",       _OBS, "binary_presence"),
    "person":               ("demographic", _OBS, "binary_presence"),
    "drug_exposure":        ("drug",        _ACT, "binary_presence"),
    "procedure_occurrence": ("procedure",   _ACT, "binary_presence"),
    "procedure":            ("procedure",   _ACT, "binary_presence"),
    "device_exposure":      ("device",      _ACT, "binary_presence"),
}
_CAT_MAX_CARD = 12          # most distinct values a text-valued code may have to be one-hot encoded
FULL = "full"               # train and val are the whole train and tuning splits


def _read_codes() -> dict:
    names = _concept_table("ehr_code_names.parquet")
    return dict(zip(names["code"].to_list(), names["name"].to_list()))


def _concept_table(name: str) -> pl.DataFrame:
    path = EHRSHOT / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build it with vocabulary/build_ehrshot.py")
    return pl.read_parquet(path)


def _read_rollup() -> dict:
    """{source_code: [ancestor concept names]} from the OMOP ontology, one and two levels up."""
    df = _concept_table("ehr_rollup.parquet")
    out: dict = {}
    for code, anc in zip(df["code"].to_list(), df["ancestor_name"].to_list()):
        out.setdefault(code, []).append(anc)
    return out


def _name(codes: dict, code: str) -> str:
    return codes.get(code) or code


_TITLES: dict | None = None


def _titles() -> dict:
    """{code: concept name}, used for the catalog's title and description only, not for feature_name."""
    global _TITLES
    if _TITLES is None:
        t = _concept_table("ehr_code_titles.parquet")
        _TITLES = dict(zip(t["code"].to_list(), t["name"].to_list()))
    return _TITLES


def _title(codes: dict, code: str) -> str:
    return _titles().get(code) or _name(codes, code)


def _is_lab(task: str) -> bool:
    return task.startswith("lab_")


# Findings in the order of all_shots_data.json; bit (13 - index) of integer_value is the finding's label.
# This mapping agrees with the k-shot labels on 253 to 256 of 256 samples per finding.
CHEXPERT_FINDINGS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Lesion", "Lung Opacity",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices",
]


def _chexpert_bit(finding: str) -> int:
    return 13 - CHEXPERT_FINDINGS.index(finding)


def _split_rows(task: str, held: set, finding: str | None = None) -> list:
    """Every labels.parquet row of the subjects in `held`, as (patient_id, t0, "positive" / "negative").

    Rows with the same subject and time are kept as separate cases; rows without a value are dropped."""
    df = (pl.read_parquet(BASE / "labels" / task / "labels.parquet")
          .filter(pl.col("subject_id").cast(pl.String).is_in(held)))
    mode = "chexpert" if task == "chexpert" else ("lab" if _is_lab(task) else "bool")
    bit = _chexpert_bit(finding) if mode == "chexpert" else None
    rows = []
    for r in df.iter_rows(named=True):
        if mode == "lab":
            iv = r["integer_value"]
            if iv is None:
                continue
            lab = "positive" if iv in (1, 2, 3) else "negative"
        elif mode == "chexpert":
            iv = r["integer_value"]
            if iv is None:
                continue
            lab = "positive" if (int(iv) >> bit) & 1 else "negative"
        else:
            bv = r["boolean_value"]
            if bv is None:
                continue
            lab = "positive" if bv else "negative"
        rows.append((str(r["subject_id"]), r["prediction_time"], lab))
    return rows


def _read_canonical(task: str, k: int, replicate: int, finding: str | None = None) -> tuple[list, list]:
    """EHRSHOT's k-shot sample as (train_dps, val_dps), lists of (patient_id, t0, "positive" / "negative").

    For chexpert the json is keyed by finding, not by task."""
    with zipfile.ZipFile(ASSETS_ZIP) as z:
        raw = z.read(f"EHRSHOT_ASSETS/benchmark/{task}/all_shots_data.json")
    top = finding if task == "chexpert" else task
    rep = json.loads(raw)[top][str(k)][str(replicate)]

    def dps(pid_key, t_key, v_key):
        return [(str(p), datetime.fromisoformat(t), "positive" if int(v) == 1 else "negative")
                for p, t, v in zip(rep[pid_key], rep[t_key], rep[v_key])]
    return (dps("patient_ids_train_k", "label_times_train_k", "label_values_train_k"),
            dps("patient_ids_val_k", "label_times_val_k", "label_values_val_k"))


def _held_out(subjects_split: dict) -> set:
    return {s for s, v in subjects_split.items() if v == "held_out"}


def _subjects_in(subjects_split: dict, split: str) -> set:
    return {s for s, v in subjects_split.items() if v == split}


def _tag(k) -> str:
    """Directory suffix of a setting: `k32`, `k128` or `full`."""
    return "full" if k == FULL else f"k{k}"


def _rebalance(train_dps, val_dps):
    """Move whole patients from train to val until val holds about half of the positives and half of the rows.

    Differs from the official EHRSHOT train / tuning split. Returns (train_dps, val_dps, number of patients moved).
    """
    def by_pid(dps):
        out: dict = {}
        for d in dps: out.setdefault(d[0], []).append(d)
        return out

    tp, vp = by_pid(train_dps), by_pid(val_dps)
    npos = lambda rows: sum(1 for r in rows if r[2] == "positive")
    tot_pos = sum(npos(r) for r in tp.values()) + sum(npos(r) for r in vp.values())
    tot_rows = len(train_dps) + len(val_dps)
    val_pos, val_rows = sum(npos(r) for r in vp.values()), len(val_dps)
    moved: list = []
    # patients with positive cases
    for pid in sorted(tp, key=lambda p: (-npos(tp[p]), p)):
        if val_pos >= tot_pos // 2 or npos(tp[pid]) == 0: break
        moved.append(pid); val_pos += npos(tp[pid]); val_rows += len(tp[pid])
    # patients with negative cases only
    for pid in sorted(p for p in tp if p not in set(moved) and npos(tp[p]) == 0):
        if val_rows >= tot_rows // 2: break
        moved.append(pid); val_rows += len(tp[pid])
    mv = set(moved)
    return ([d for d in train_dps if d[0] not in mv],
            val_dps + [d for d in train_dps if d[0] in mv], len(mv))


def _read_splits() -> dict:
    sp = pl.read_parquet(BASE / "metadata" / "subject_splits.parquet")
    return {str(s): v for s, v in zip(sp["subject_id"].to_list(), sp["split"].to_list())}


def _events_for(subjects: set):
    """{patient_id: [(time, code, table, numeric_value, text_value)]}"""
    subj_int = {int(s) for s in subjects}
    keep = set(_TABLE_MAP)
    out: dict = {}
    for shard in sorted(glob.glob(str(OMOP / "data" / "*.parquet"))):
        df = (pl.read_parquet(shard, columns=["subject_id", "time", "code", "numeric_value", "text_value", "table"])
              .filter(pl.col("subject_id").is_in(subj_int) & pl.col("table").is_in(keep)))
        for sid, t, code, nv, tv, tab in df.iter_rows():
            out.setdefault(str(sid), []).append((t, code, tab, nv, tv))
    return out


def _cat_vocab(events: dict) -> dict:
    """{code: [sorted distinct text values]} for lab / observation codes with 2 to _CAT_MAX_CARD values."""
    vals: dict = {}
    for evs in events.values():
        for (_t, code, tab, nv, tv) in evs:
            if nv is None and tv is not None and _TABLE_MAP.get(tab, (None,))[0] in ("lab", "observation"):
                vals.setdefault(code, set()).add(tv)
    return {c: sorted(v) for c, v in vals.items() if 1 < len(v) <= _CAT_MAX_CARD}


def write_dataset(task: str, out, k: int, replicate: int = 0,
                  base_features=("age", "is_female"), lookback_days: int | None = None,
                  finding: str | None = None, rebalance_dev: bool = False) -> Path:
    """Write the dataset of one task for `k` (a shot count or FULL).

    lookback_days applies to numeric measurements (None = 365); coded events use the full record.
    """
    from harness.dataset.loader import validate_dataset
    from collections import defaultdict
    if task == "chexpert" and finding not in CHEXPERT_FINDINGS:
        raise ValueError(f"chexpert requires --finding in {CHEXPERT_FINDINGS}")
    if rebalance_dev and k != FULL:
        raise ValueError("--rebalance-dev needs --k full")
    out = Path(out)
    codes = _read_codes()
    splits = _read_splits()
    held = _held_out(splits)
    sealed_dps = _split_rows(task, held, finding)
    if k == FULL:
        tr = _split_rows(task, _subjects_in(splits, "train"), finding)
        va = _split_rows(task, _subjects_in(splits, "tuning"), finding)
        if rebalance_dev:
            n0 = sum(1 for d in va if d[2] == "positive")
            tr, va, nmv = _rebalance(tr, va)
            print(f"[ehrshot] {task}: moved {nmv} train patients to val; val positives "
                  f"{n0} -> {sum(1 for d in va if d[2] == 'positive')}")
    else:
        tr, va = _read_canonical(task, k, replicate, finding)
    rows = ([(*d, "train") for d in tr] + [(*d, "val") for d in va]
            + [(*d, "sealed") for d in sealed_dps])
    frame = pl.DataFrame([
        {"patient_id": pid, "case_id": f"{pid}_{split}_{i}", "t0": t0, "label": lab, "split": split}
        for i, (pid, t0, lab, split) in enumerate(rows)])
    for b in base_features:
        frame = frame.with_columns(pl.lit(None).alias(b))

    subs = set(frame["patient_id"].to_list())
    ev = _events_for(subs)
    catvocab = _cat_vocab(ev)
    # cases with the same (patient, t0) share one set of features
    key_to_cids = defaultdict(list)
    for r in frame.iter_rows(named=True):
        key_to_cids[(r["patient_id"], r["t0"])].append(r["case_id"])

    rollup = _read_rollup()
    STREAM_N = 15                         # most recent points kept per stream
    meas_lookback = lookback_days or 365  # days, numeric measurements only
    feat_rows, catalog = [], {}
    def addcat(fn, code, tab, sem, title=None):
        if fn not in catalog:
            t = title or _title(codes, code)
            catalog[fn] = {"feature_name": fn, "namespace": code.split("/", 1)[0], "source_code": code,
                           "title": t, "description": t, "aliases": f"{t} | {code}",
                           "source_table": tab, "semantic_type": sem}

    # Features per case: numeric measurements and coded events as streams of the last STREAM_N points plus a
    # "[count]" over all points in the window, counts per ontology ancestor ("[rollup]"), text values one-hot.
    demographics: dict = {}                                     # cid -> {"age": years, "is_female": 0/1}
    for (pid, t0), cids in key_to_cids.items():
        num_series: dict = {}                                   # name -> ([(offset, value)], table, kind, code)
        code_occ: dict = {}                                     # name -> ([offset], table, kind, code)
        roll_occ: dict = {}                                     # name -> ([offset], table, kind, code)
        cat_latest: dict = {}                                   # code -> (offset, text value)
        birth, sex = None, None
        for (t, code, tab, nv, tv) in ev.get(pid, []):
            if code == "MEDS_BIRTH":
                birth = t
            elif code in ("Gender/F", "Gender/M"):
                sex = 1.0 if code == "Gender/F" else 0.0
            pref, kind, sem = _TABLE_MAP.get(tab, ("event", _OBS, "numeric"))
            if t is not None and t >= t0:  continue             # only events before t0
            offset_d = (t0 - t).total_seconds() / 86400.0       # fractional days
            if kind == _ACT and offset_d <= 0:  continue
            nm = _name(codes, code)
            if nv is not None:                                   # numeric measurement
                if offset_d > meas_lookback:  continue
                num_series.setdefault(f"{pref}: {nm}", ([], tab, kind, code))[0].append((offset_d, float(nv)))
            elif tv is not None and code in catvocab:            # text value, latest one kept
                cur = cat_latest.get(code)
                if cur is None or offset_d < cur[0]:
                    cat_latest[code] = (offset_d, tv)
            elif tv is None:                                     # coded event, full record
                code_occ.setdefault(f"{pref}: {nm}", ([], tab, kind, code))[0].append(offset_d)
                for anc in rollup.get(code, ()):
                    roll_occ.setdefault(f"{pref}: {anc} [rollup]", ([], tab, kind, code))[0].append(offset_d)

        local = []                                               # (feature name, offset, value, kind)
        for fn, (series, tab, kind, code) in num_series.items():
            series.sort(key=lambda p: p[0])                      # most recent first
            keep = series[:STREAM_N]
            for o, v in keep:
                local.append((fn, float(o), v, kind))
            addcat(fn, code, tab, "numeric")
            local.append((f"{fn} [count]", float(keep[0][0]), float(len(series)), kind))
            addcat(f"{fn} [count]", code, tab, "binary_presence", f"{_title(codes, code)} [count]")
        for fn, (occ, tab, kind, code) in code_occ.items():
            occ.sort()
            for o in occ[:STREAM_N]:
                local.append((fn, float(o), 1.0, kind))
            addcat(fn, code, tab, "binary_presence")
            local.append((f"{fn} [count]", float(occ[0]), float(len(occ)), kind))
            addcat(f"{fn} [count]", code, tab, "binary_presence", f"{_title(codes, code)} [count]")
        for rf, (occ, tab, kind, code) in roll_occ.items():
            local.append((rf, float(min(occ)), float(len(occ)), kind))
            addcat(rf, code, tab, "binary_presence", rf.split(": ", 1)[-1])
        for code, (off, obsval) in cat_latest.items():
            for v in catvocab[code]:
                fn = f"lab: {_name(codes, code)} = {v}"
                local.append((fn, float(off), 1.0 if v == obsval else 0.0, _OBS))
                addcat(fn, code, "categorical", "numeric", v)
        age = ((t0 - birth).total_seconds() / 86400.0 / 365.25) if (birth is not None and t0 > birth) else None
        for cid in cids:
            demographics[cid] = {"age": age, "is_female": sex}
            for (fn, off, val, kind) in local:
                feat_rows.append((cid, fn, off, val, kind))

    features = pl.DataFrame(feat_rows, schema=["case_id", "feature_name", "offset_d", "value", "kind"], orient="row")
    for b in base_features:
        if b in ("age", "is_female"):
            frame = frame.with_columns(
                pl.col("case_id").map_elements(lambda c, _b=b: demographics.get(c, {}).get(_b),
                                               return_dtype=pl.Float64).alias(b))
    cat = pl.DataFrame(list(catalog.values()))
    validate_dataset(frame, features)
    out.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out / "cases.parquet")
    features.write_parquet(out / "features.parquet")
    cat.write_parquet(out / "feature_catalog.parquet")
    dist = {s: dict(frame.filter(pl.col("split") == s).group_by("label").len().iter_rows())
            for s in ("train", "val", "sealed")}
    print(f"[ehrshot] {task} {_tag(k)} rep={replicate}: {frame.height} cases {dist} · "
          f"{features.height} feat rows · {cat.height} feats → {out}")
    return out


def _main(argv=None):
    ap = argparse.ArgumentParser(description="EHRSHOT benchmark → dataset")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", required=True, help="EHRSHOT shot count (1..128), or `full`")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--rebalance-dev", action="store_true",
                    help="full only: move train patients into val until both carry half the positives")
    ap.add_argument("--lookback-days", type=int, default=None)
    ap.add_argument("--finding", default=None, help="chexpert finding name (one of the 14)")
    a = ap.parse_args(argv)
    k = FULL if a.k.lower() == FULL else int(a.k)
    write_dataset(a.task, a.out, k, a.replicate, lookback_days=a.lookback_days,
                  finding=a.finding, rebalance_dev=a.rebalance_dev)


if __name__ == "__main__":
    _main()
