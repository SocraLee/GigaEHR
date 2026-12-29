"""Remove events of the index admission's own care from a diagnosis dataset.

meds_events uses actions before t0 and observations up to t0 + obs_window_h. This filter also drops
  (a) ICD procedures and HCPCS rows of the index admission: they carry only a date, which MEDS stamps at midnight,
      so a procedure on the day of admission appears before t0;
  (b) ICU admission / discharge, hospital discharge and ED events at or after t0;
  (c) every other action of the index admission before t0 (treatment in the emergency department).
All other observations and the actions of earlier admissions are kept. The replaced rows are saved in
firewall_prefilter_rows.parquet.

    python -m harness.dataset.data_adaptors.mimic.diagnosis_firewall --dataset <dir> [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import meds_reader
import polars as pl

from harness.dataset.data_adaptors.mimic import knowledge as K
from harness.dataset.data_adaptors.mimic import meds_events

CAREFLOW = ("ICU_ADMISSION", "ICU_DISCHARGE", "HOSPITAL_DISCHARGE", "ED_OUT", "ED_REGISTRATION")
NUMERIC_ACTION_PREFIXES = meds_events._ACTION_PREFIXES  # actions with a value (infusion rate, fluid input)
_SUFFIX = re.compile(r" \[(count|time_since|time_since_first|latest)\]$")
RULES = {"a": "date-only procedure/HCPCS billed to the index admission (stamped before admittime)",
         "b": "care-flow event (ICU admission/discharge, hospital discharge, ED out/registration) at/after t0",
         "c": "any action of the index admission stamped before t0 (the same episode's ED treatment: "
              "medications, procedures, transfers, orders, infusions)"}


def _scanned(fam: str) -> bool:
    return fam in meds_events._ACTION_FAMILIES or fam in CAREFLOW or fam.startswith(meds_events._ACTION_PREFIXES)


def _dated_procedure(code: str) -> bool:
    return code.startswith("PROCEDURE//ICD//") or code.startswith("HCPCS//")


def _base(name: str) -> str:
    return _SUFFIX.sub("", name)


def _scan(subjects, by_pid: dict, window_h: int, train_pids: frozenset, drop_icd: tuple):
    """(pts, numdel, keys, vocab) for one share of subjects; flag is the rule "a", "b", "c", or "" for a kept point.

    by_pid is {patient_id: [(case_id, hadm_id, t0)]}.
    pts     [(case_id, code, name, offset_d, kind, flag)], events without a value: all points of each
            (case, feature) that has a flagged one
    numdel  [(case_id, name, offset_d, flag)], flagged points of actions with a value
    keys    [(case_id, time, code, flag)], points flagged by rules a and c
    vocab   codes seen in the train patients
    """
    W = timedelta(hours=window_h)
    pts, numdel, keys, vocab = [], [], [], set()
    for s in subjects:
        pid = int(s.subject_id)
        cases = by_pid.get(pid)
        ev = []
        for e in s.events:
            if e.time is None:
                continue
            code = str(e.code)
            fam = code.split("//")[0]
            if not _scanned(fam):
                continue
            if drop_icd and meds_events._is_label_code(code, drop_icd):
                continue
            ev.append((e.time, code, fam, e.hadm_id))
            if pid in train_pids:
                vocab.add(code)
        if not cases:                                   # read for the vocabulary only
            continue
        for cid, H, t0 in cases:
            cutoff = t0 + W
            case_pts, flagged = [], set()
            for t, code, fam, h in ev:
                kind = meds_events._kind(code)
                if t >= t0 and (kind == meds_events._ACT or t > cutoff):
                    continue
                name = meds_events._feature_name(code, {})
                if name is None:
                    continue
                offset_d = (t0 - t).total_seconds() / 86400.0
                window = meds_events._window_days(name)
                if window is not None and offset_d > window:
                    continue
                if h == H and _dated_procedure(code):
                    flag = "a"
                elif fam in CAREFLOW and t >= t0:
                    flag = "b"
                elif h == H and kind == meds_events._ACT:
                    flag = "c"
                else:
                    flag = ""
                if flag:
                    flagged.add(name)
                    if flag != "b":
                        keys.append((cid, t, code, flag))
                case_pts.append((code, name, offset_d, kind, flag, fam))
            for code, name, offset_d, kind, flag, fam in case_pts:
                if name not in flagged:
                    continue
                if fam.startswith(NUMERIC_ACTION_PREFIXES):
                    if flag:
                        numdel.append((cid, name, offset_d, flag))
                else:
                    pts.append((cid, code, name, offset_d, kind, flag))
    return pts, numdel, keys, vocab


def _emit(pts, vocab: set, catalog_names: set, drop_flags: set):
    """Feature rows of events without a value, built as in meds_events._emit, leaving out flags in `drop_flags`."""
    stream = {_base(n) for n in catalog_names if n.endswith(" [count]")}
    by, kind_of = collections.defaultdict(list), {}
    for cid, code, name, off, kind, flag in pts:
        if code not in vocab or (name not in catalog_names and name not in stream):
            continue
        if flag in drop_flags:
            continue
        by[(cid, name)].append(off)
        kind_of[name] = kind
    rows = []
    for (cid, name), offs in by.items():
        kd = kind_of[name]
        if name in stream and K.AGGREGATE_VALUELESS_STREAMS:
            offs = sorted(offs, reverse=True)                                # oldest first
            first, last = offs[0], offs[-1]
            rows.append((cid, f"{name} [count]", last, float(len(offs)), kd))
            rows.append((cid, f"{name} [time_since]", last, last, kd))
            rows.append((cid, f"{name} [time_since_first]", first, first, kd))
        else:
            rows.extend((cid, name, off, 1.0, kd) for off in offs)
    return pl.DataFrame(rows, schema={"case_id": pl.Utf8, "feature_name": pl.Utf8, "offset_d": pl.Float64,
                                      "value": pl.Float64, "kind": pl.Utf8}, orient="row")


def _canon(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("case_id", "feature_name", "offset_d", "value", "kind").sort(
        ["case_id", "feature_name", "offset_d", "value", "kind"])


def apply(dataset_dir, meds_db=None, num_threads: int = 16, check: bool = True,
          dry_run: bool = False, vocab_train_pids=None) -> dict:
    """Filter the dataset in place (nothing is written with dry_run) and return the report.

    vocab_train_pids: train patients that defined the feature vocabulary, if not the current train split.
    """
    from harness.dataset.loader import validate_dataset

    t_start = time.time()
    root = Path(dataset_dir)
    meta = json.loads((root / "build_meta.json").read_text())
    W = int(meta["obs_window_h"])
    applied = set(meta.get("admission_firewall", {}).get("rules", []))      # rules applied before
    drop_icd = tuple(meta.get("drop_icd", ()) or ())
    cases = pl.read_parquet(root / "cases.parquet")
    feats = pl.read_parquet(root / "features.parquet")
    catalog = pl.read_parquet(root / "feature_catalog.parquet")
    catalog_names = set(catalog["feature_name"].to_list())

    by_pid = collections.defaultdict(list)
    for r in cases.iter_rows(named=True):
        by_pid[int(r["patient_id"])].append((r["case_id"], int(r["case_id"]), r["t0"]))
    train_pids = frozenset(int(p) for p in cases.filter(pl.col("split") == "train")["patient_id"].to_list())
    if vocab_train_pids is not None:
        train_pids = frozenset(int(p) for p in vocab_train_pids)
    db_path = meds_db or meta["meds_db"]
    db = meds_reader.SubjectDatabase(db_path, num_threads=num_threads)
    sub = db.filter(sorted(set(by_pid) | set(train_pids)))
    pts, numdel, keys, vocab = [], [], [], set()
    try:
        for p, nd, k, v in sub.map(functools.partial(_scan, by_pid=dict(by_pid), window_h=W,
                                                     train_pids=train_pids, drop_icd=drop_icd)):
            pts.extend(p); numdel.extend(nd); keys.extend(k); vocab |= v
    finally:                                   # stops the worker processes
        db.terminate()
    n_flag = collections.Counter(p[5] for p in pts if p[5]) + collections.Counter(d[3] for d in numdel)
    print(f"[firewall] {meta['task']}: scanned {len(by_pid):,} subjects → {len(pts):,} points in affected pairs; "
          f"flagged a {n_flag['a']:,} / b {n_flag['b']:,} / c {n_flag['c']:,}; already applied {sorted(applied) or '-'} "
          f"({time.time() - t_start:.0f}s)")

    # dataset rows of the affected (case, base feature) pairs
    pairs = pl.DataFrame({"case_id": [p[0] for p in pts], "_b": [p[2] for p in pts]},
                         schema={"case_id": pl.Utf8, "_b": pl.Utf8}).unique()
    feats = feats.with_columns(pl.col("feature_name").str.replace(_SUFFIX.pattern, "").alias("_b"))
    feats = feats.join(pairs.with_columns(pl.lit(True).alias("_aff")), on=["case_id", "_b"], how="left") \
                 .with_columns(pl.col("_aff").fill_null(False))
    old_aff = _canon(feats.filter(pl.col("_aff")))
    if check:                                   # the rules applied before must reproduce the dataset
        rep = _canon(_emit(pts, vocab, catalog_names, drop_flags=applied))
        if not old_aff.equals(rep):
            only_old = old_aff.join(rep, on=list(rep.columns), how="anti")
            only_new = rep.join(old_aff, on=list(rep.columns), how="anti")
            raise RuntimeError(
                f"self-test failed: re-emission with rules {sorted(applied) or 'none'} does not reproduce the "
                f"dataset ({old_aff.height:,} vs {rep.height:,} rows; {only_old.height:,} only in the dataset, "
                f"{only_new.height:,} only re-emitted). First differences: {only_old.head(5).to_dicts()} / "
                f"{only_new.head(5).to_dicts()}")
        print(f"[firewall] self-test passed: {old_aff.height:,} rows of {pairs.height:,} affected pairs reproduced exactly")
    new_aff = _emit(pts, vocab, catalog_names, drop_flags=set(RULES))
    rest = feats.filter(~pl.col("_aff")).drop("_aff", "_b")
    nd_rows = pl.DataFrame({"case_id": [d[0] for d in numdel], "feature_name": [d[1] for d in numdel],
                            "offset_d": [d[2] for d in numdel]},
                           schema={"case_id": pl.Utf8, "feature_name": pl.Utf8, "offset_d": pl.Float64}).unique()
    num_removed = rest.join(nd_rows, on=["case_id", "feature_name", "offset_d"], how="semi")
    rest = rest.join(nd_rows, on=["case_id", "feature_name", "offset_d"], how="anti")
    out = pl.concat([rest, new_aff], how="vertical")
    kept_names = set(out["feature_name"].unique().to_list())
    pruned = sorted(n for n in catalog_names if n not in kept_names)
    catalog_out = catalog.filter(pl.col("feature_name").is_in(kept_names))
    validate_dataset(cases, out)

    def _rule(flag):
        cs = {p[0] for p in pts if p[5] == flag} | {d[0] for d in numdel if d[3] == flag}
        top = collections.Counter(p[2] for p in pts if p[5] == flag and p[1] in vocab)
        return {"points_dropped": n_flag[flag], "cases": len(cs), "top_features": top.most_common(15)}
    report = {
        "task": meta["task"], "dataset": str(root), "obs_window_h": W, "rules": RULES, "self_test": check,
        "rules_already_applied": sorted(applied),
        "n_rows_before": feats.height, "n_rows_after": out.height,
        "affected_pairs": pairs.height, "affected_rows_before": old_aff.height, "affected_rows_after": new_aff.height,
        "numeric_action_rows_removed": num_removed.height,
        "rule_a": _rule("a"), "rule_b": _rule("b"), "rule_c": _rule("c"),
        "features_before": len(catalog_names), "features_after": catalog_out.height,
        "features_pruned": pruned[:50], "n_features_pruned": len(pruned),
        "applied_at": datetime.now().isoformat(timespec="seconds"), "dry_run": dry_run,
    }
    if not dry_run:
        prior = root / "firewall_prefilter_rows.parquet"            # replaced rows of all passes
        removed_now = pl.concat([old_aff, _canon(num_removed)], how="vertical")
        if prior.exists():
            removed_now = pl.concat([pl.read_parquet(prior), removed_now], how="vertical")
        removed_now.write_parquet(prior)
        out.write_parquet(root / "features.parquet")
        catalog_out.write_parquet(root / "feature_catalog.parquet")
        meta["n_feature_rows"], meta["n_features"] = out.height, catalog_out.height
        meta["admission_firewall"] = {"rules": sorted(RULES), "applied_at": report["applied_at"]}
        (root / "build_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if not dry_run:
        (root / "firewall_meta.json").write_text(json.dumps(report, indent=2, default=str))
    report["runtime_s"] = round(time.time() - t_start)
    print(f"[firewall] {meta['task']}: rows {feats.height:,} → {out.height:,}; features {len(catalog_names):,} → "
          f"{catalog_out.height:,}; rule (a) {n_flag['a']:,} points / {report['rule_a']['cases']:,} cases; "
          f"rule (b) {n_flag['b']:,} / {report['rule_b']['cases']:,}; rule (c) {n_flag['c']:,} / {report['rule_c']['cases']:,}"
          f"{' [dry run]' if dry_run else ''} ({report['runtime_s']}s)")
    return report


def _main(argv=None):
    ap = argparse.ArgumentParser(description="admission firewall post-filter for a built MEDS dx dataset")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meds-db", default=None, help="override build_meta.json's meds_db")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-check", action="store_true", help="skip the exact re-emission self-test")
    ap.add_argument("--dry-run", action="store_true", help="report what would be removed; write nothing")
    a = ap.parse_args(argv)
    apply(a.dataset, meds_db=a.meds_db, num_threads=a.threads, check=not a.no_check,
          dry_run=a.dry_run)


if __name__ == "__main__":
    _main()
