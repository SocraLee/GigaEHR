"""MIMIC-IV 3.1 MEDS events -> dataset, for cases supplied by a task builder.

Feature value types:
    numeric      a measurement                       lab: Creatinine
    categorical  text value, one-hot                 lab: Heart Rhythm = AF (Atrial Fib)
    binary       an event without a value            diagnosis: Type 2 diabetes

A feature is a stream if some training case has more than one point for it, else a single point.
"""
from __future__ import annotations

import collections
import json
import os
from datetime import timedelta
from pathlib import Path

import meds_reader
import polars as pl

from harness.dataset.data_adaptors.mimic import knowledge as K

# item dictionaries: d_labitems.csv in this folder, d_items.csv in ../icu
DICT_HOSP = Path(os.environ.get("GIGAEHR_MIMIC_DICT_HOSP", "data/mimiciv/3.1/hosp"))

_OBS, _ACT = "observation", "action"
# actions: only events strictly before t0 are used
_ACTION_FAMILIES = frozenset({"MEDICATION", "DIAGNOSIS", "PROCEDURE", "DRG", "HCPCS", "TRANSFER_TO"})
# also actions, matched by prefix (INFUSION_START, INFUSION_END, ...)
_ACTION_PREFIXES = ("INFUSION", "SUBJECT_FLUID_INPUT")
# largest share of cohort subjects that may be missing from the database
MAX_ABSENT_SUBJECTS = 0.01
# event families left out of the feature pool
_SKIP_FAMILIES = frozenset({"MEDS_BIRTH", "MEDS_DEATH", "GENDER", "RACE", "INSURANCE",
                            "LANGUAGE", "MARITAL_STATUS"})


def _dicts() -> tuple[dict, dict]:
    """({itemid: label}, {itemid: category}); only ICU chart items (d_items) have a category."""
    label, category = {}, {}
    lab = pl.read_csv(str(DICT_HOSP / "d_labitems.csv"), infer_schema_length=0)
    for r in lab.iter_rows(named=True):
        label[str(r["itemid"])] = r["label"]
    icu = pl.read_csv(str(DICT_HOSP.parent / "icu" / "d_items.csv"), infer_schema_length=0)
    for r in icu.iter_rows(named=True):
        label[str(r["itemid"])] = r["label"]
        category[str(r["itemid"])] = r["category"]
    return label, category


def _feature_name(code: str, label: dict) -> str | None:
    """Readable name with a category prefix, or None for a skipped family."""
    p = code.split("//")
    fam = p[0]
    if fam in _SKIP_FAMILIES:
        return None
    if fam == "LAB" and len(p) >= 2:
        return "lab: " + str(label.get(p[1], p[1]))
    if fam == "MEDICATION" and len(p) >= 3:
        drug = p[2] if p[1] in K.MEDICATION_ORDER_VERBS else p[1]
        return "medication: " + drug
    if fam == "DIAGNOSIS" and len(p) >= 4:
        return "diagnosis: " + p[3]
    if fam == "PROCEDURE" and len(p) >= 4:
        return "procedure: " + p[3]
    if fam == "DRG":
        return "drg: " + p[-1]
    if fam == "TRANSFER_TO":
        return "care: " + (p[-1] if len(p) > 1 else "transfer")
    if fam.startswith("INFUSION"):
        return "infusion: " + (p[1] if len(p) > 1 else fam.lower())
    # vitals and other families without a code: the family name itself
    return fam.split("(")[0].strip().lower() and "vital: " + fam.split("(")[0].strip().lower()


def _kind(code: str) -> str:
    fam = code.split("//")[0]
    return _ACT if (fam in _ACTION_FAMILIES or fam.startswith(_ACTION_PREFIXES)) else _OBS


def _window_days(name: str) -> int | None:
    """Look-back in days for a feature name; None = full record."""
    bucket = "history" if name.split(":", 1)[0] in ("diagnosis", "procedure", "drg", "medication",
                                                    "care") else "measurement"
    return K.LOOKBACK_DAYS[bucket]


def _as_number(text: str):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def _as_bp(text: str):
    """'110/70' -> (110.0, 70.0); None if it is not a pair."""
    parts = str(text).split("/")
    if len(parts) != 2:
        return None
    hi, lo = _as_number(parts[0]), _as_number(parts[1])
    return (hi, lo) if hi is not None and lo is not None else None


def classify_codes(db, train_pids: set, label: dict, category: dict) -> dict:
    """{code: {"name", "type", "levels"}} from the events of the train patients.

    type: numeric, numeric_text (numbers stored as text), blood_pressure, categorical or binary;
    levels: the most frequent values of a categorical code, else empty.
    """
    stat = collections.defaultdict(
        lambda: {"n": 0, "num": 0, "parse": 0, "bp": 0, "vals": collections.Counter()})
    for pid in train_pids:
        if int(pid) not in db:
            continue
        for e in db[int(pid)].events:
            code = str(e.code)
            fam = code.split("//")[0]
            if fam in _SKIP_FAMILIES:
                continue
            if not K.chart_category_allowed(category.get(code.split("//")[1] if "//" in code else "")):
                continue
            s = stat[code]
            s["n"] += 1
            if getattr(e, "numeric_value", None) is not None:
                s["num"] += 1
                continue
            tv = getattr(e, "text_value", None)
            if tv is None:
                continue
            if _as_number(tv) is not None:
                s["parse"] += 1
            elif K.BLOOD_PRESSURE_SPLIT and _as_bp(tv) is not None:
                s["bp"] += 1
            if len(s["vals"]) < 400:
                s["vals"][str(tv)] += 1

    out = {}
    for code, s in stat.items():
        name = _feature_name(code, label)
        if not name:
            continue
        n_text = sum(s["vals"].values())
        if s["num"] > 0 and s["num"] >= n_text:
            kind = "numeric"
        elif n_text and (s["bp"] / n_text) >= K.NUMERIC_PARSE_MIN_FRACTION:
            kind = "blood_pressure"
        elif n_text and (s["parse"] / n_text) >= K.NUMERIC_PARSE_MIN_FRACTION:
            kind = "numeric_text"
        elif n_text:
            kind = "categorical"
        else:
            kind = "binary"
        levels = [v for v, _ in s["vals"].most_common(K.CATEGORICAL_TOP_K)] if kind == "categorical" else []
        out[code] = {"name": name, "type": kind, "levels": levels}
    return out


def demographics(db, pids: set) -> dict:
    """{pid: (birth_time, is_female)}, each None if not recorded; subjects not in the database are left out."""
    out = {}
    for pid in pids:
        p = int(pid)
        if p not in db:
            continue
        birth, female = None, None
        for e in db[p].events:
            code = str(e.code)
            if code == "MEDS_BIRTH" and e.time is not None:
                birth = e.time
            elif code.startswith("GENDER//"):
                female = code.split("//")[-1].upper().startswith("F")
            if birth is not None and female is not None:
                break
        out[p] = (birth, female)
    return out


def _is_label_code(code: str, drop_icd: tuple[str, ...]) -> bool:
    """True for `DIAGNOSIS//ICD//<9|10>//<code>` when code starts with one of the `drop_icd` prefixes."""
    p = code.split("//")
    return p[0] == "DIAGNOSIS" and len(p) >= 4 and p[3].startswith(drop_icd)


def _collect(db, cases: pl.DataFrame, spec: dict, obs_window_h: int = 0,
             drop_icd: tuple[str, ...] = ()) -> dict:
    """{case_id: {feature_name: [(offset_d, value)]}}, offset_d in days before t0 (negative after t0).

    Actions are read strictly before t0, observations up to and including t0 + `obs_window_h`, both
    within the look-back of `_window_days`.
    Diagnoses whose ICD code starts with a `drop_icd` prefix are skipped.
    """
    by_pid = collections.defaultdict(list)
    for r in cases.iter_rows(named=True):
        by_pid[int(r["patient_id"])].append((r["case_id"], r["t0"]))
    per_case: dict = {}
    absent = []
    for pid, points in by_pid.items():
        if pid not in db:
            absent.append(pid)
            for cid, _ in points:
                per_case.setdefault(cid, {})
            continue
        events = [(e.time, str(e.code), getattr(e, "numeric_value", None),
                   getattr(e, "text_value", None)) for e in db[pid].events if e.time is not None]
        for cid, t0 in points:
            cutoff = t0 + timedelta(hours=obs_window_h)
            streams = per_case.setdefault(cid, {})
            for t, code, nv, tv in events:
                s = spec.get(code)
                if s is None:
                    continue
                if drop_icd and _is_label_code(code, drop_icd):
                    continue
                if t >= t0 and (_kind(code) == _ACT or t > cutoff):
                    continue
                offset_d = (t0 - t).total_seconds() / 86400.0
                window = _window_days(s["name"])
                if window is not None and offset_d > window:
                    continue
                for name, value in _values(s, nv, tv):
                    streams.setdefault(name, []).append((offset_d, value))
    # subjects missing from the database are kept as cases without features, up to MAX_ABSENT_SUBJECTS
    if len(absent) > MAX_ABSENT_SUBJECTS * len(by_pid):
        raise RuntimeError(
            f"{len(absent)} of {len(by_pid)} cohort subjects are missing from the events database "
            f"({len(absent) / len(by_pid):.1%}); every one of them would be an empty case. "
            f"First few: {absent[:5]}")
    return per_case


def _values(spec: dict, nv, tv):
    """Yield the (feature_name, value) pairs of one event."""
    kind, name = spec["type"], spec["name"]
    if kind == "numeric":
        if nv is not None:
            yield name, float(nv)
    elif kind == "numeric_text":
        v = _as_number(tv)
        if v is not None:
            yield name, v
    elif kind == "blood_pressure":
        pair = _as_bp(tv)
        if pair:
            yield f"{name} (systolic)", pair[0]
            yield f"{name} (diastolic)", pair[1]
    elif kind == "categorical":
        if tv is None:
            return
        level = str(tv) if str(tv) in spec["levels"] else K.OTHER_CATEGORY
        yield f"{name} = {level}", 1.0
    else:
        yield name, 1.0


def _shape(per_case: dict, train_cases: set) -> dict:
    """{feature: "stream" if any case of `train_cases` has more than one point, else "single"}"""
    shape = {}
    for cid, streams in per_case.items():
        for name, points in streams.items():
            if cid in train_cases and len(points) > 1:
                shape[name] = "stream"
            else:
                shape.setdefault(name, "single")
    return shape


def _semantic(feature: str, value_kind: str) -> str:
    return {"categorical": "categorical_onehot", "binary": "binary_presence"}.get(value_kind, "numeric")


def _emit(per_case: dict, shape: dict, kind_of: dict, value_kind: dict):
    """(feature rows, {feature_name: catalog entry}).

    Streams of events without a value become count, days since last and days since first; a categorical level gets
    one extra `[latest]` row at its most recent occurrence.
    """
    rows, catalog = [], {}

    def cat(name, semantic, title=None):
        if name not in catalog:
            base = title or name
            catalog[name] = {"feature_name": name, "namespace": name.split(":", 1)[0],
                             "source_code": name, "title": base, "description": base,
                             "aliases": base, "source_table": name.split(":", 1)[0],
                             "semantic_type": semantic}

    for cid, streams in per_case.items():
        for name, points in streams.items():
            vk, kd = value_kind.get(name, "binary"), kind_of.get(name, _OBS)
            points = sorted(points, key=lambda p: -p[0])          # oldest first, newest last
            if vk == "binary" and shape.get(name) == "stream" and K.AGGREGATE_VALUELESS_STREAMS:
                first, last = points[0][0], points[-1][0]
                rows.append((cid, f"{name} [count]", last, float(len(points)), kd))
                rows.append((cid, f"{name} [time_since]", last, last, kd))
                rows.append((cid, f"{name} [time_since_first]", first, first, kd))
                cat(f"{name} [count]", "numeric", f"{name} — number of occurrences")
                cat(f"{name} [time_since]", "numeric", f"{name} — days since the most recent")
                cat(f"{name} [time_since_first]", "numeric", f"{name} — days since the first")
                continue
            for offset_d, value in points:
                rows.append((cid, name, offset_d, value, kd))
            cat(name, _semantic(name, vk))
            if vk == "categorical":
                latest_off, latest_val = points[-1]
                rows.append((cid, f"{name} [latest]", latest_off, latest_val, kd))
                cat(f"{name} [latest]", "binary_presence", f"{name} — most recent observation")
    return rows, catalog


def write_dataset(out, *, cases: pl.DataFrame, meds_db: str, obs_window_h: int = 0, label_name: str = "",
                  drop_icd: tuple[str, ...] = ()) -> Path:
    """Write the dataset for `cases` (patient_id, case_id, t0, label, split) from the database `meds_db` and return
    its directory."""
    from harness.dataset.loader import validate_dataset

    out = Path(out)
    label_map, category_map = _dicts()
    db = meds_reader.SubjectDatabase(meds_db)

    train = cases.filter(pl.col("split") == "train")
    train_pids = set(train["patient_id"].to_list())
    spec = classify_codes(db, train_pids, label_map, category_map)
    per_case = _collect(db, cases, spec, obs_window_h, drop_icd)
    shape = _shape(per_case, set(train["case_id"].to_list()))

    kind_of, value_kind = {}, {}
    for code, s in spec.items():
        if s["type"] == "blood_pressure":
            names, vk = [f"{s['name']} (systolic)", f"{s['name']} (diastolic)"], "numeric"
        elif s["type"] == "categorical":
            names, vk = [f"{s['name']} = {lv}" for lv in s["levels"] + [K.OTHER_CATEGORY]], "categorical"
        else:
            names, vk = [s["name"]], ("binary" if s["type"] == "binary" else "numeric")
        for nm in names:
            value_kind[nm], kind_of[nm] = vk, _kind(code)

    rows, catalog = _emit(per_case, shape, kind_of, value_kind)

    demo = demographics(db, set(cases["patient_id"].to_list()))
    ages, sexes = [], []
    for r in cases.iter_rows(named=True):
        birth, female = demo.get(int(r["patient_id"]), (None, None))
        ages.append((r["t0"] - birth).total_seconds() / 31557600.0 if birth else None)
        sexes.append(None if female is None else (1.0 if female else 0.0))
    cdf = cases.select("patient_id", "case_id", "t0", "label", "split").with_columns(
        pl.Series("age", ages, dtype=pl.Float64), pl.Series("is_female", sexes, dtype=pl.Float64))

    features = pl.DataFrame(rows, schema=["case_id", "feature_name", "offset_d", "value", "kind"],
                            orient="row")
    validate_dataset(cdf, features)
    out.mkdir(parents=True, exist_ok=True)
    cdf.write_parquet(out / "cases.parquet")
    features.write_parquet(out / "features.parquet")
    pl.DataFrame(list(catalog.values())).write_parquet(out / "feature_catalog.parquet")
    n_stream = sum(1 for v in shape.values() if v == "stream")
    (out / "build_meta.json").write_text(json.dumps({
        "task": label_name, "meds_db": meds_db, "obs_window_h": obs_window_h,
        "n_cases": cdf.height, "n_feature_rows": features.height, "n_features": len(catalog),
        "n_stream_features": n_stream, "n_single_point_features": len(shape) - n_stream,
        "value_types": dict(collections.Counter(value_kind.values())),
        "label_dist": {s: dict(cdf.filter(pl.col("split") == s)["label"].value_counts().iter_rows())
                       for s in ("train", "val", "sealed")},
        "knowledge": {k: getattr(K, k) for k in
                      ("CATEGORICAL_TOP_K", "LOOKBACK_DAYS", "NUMERIC_PARSE_MIN_FRACTION",
                       "AGGREGATE_VALUELESS_STREAMS", "MEDICATION_STATUS_AS_FEATURE")},
        "blocked_chart_categories": sorted(K.CHART_CATEGORY_BLOCKLIST),
    }, indent=2, default=str))
    print(f"[meds_events] {label_name}: {cdf.height:,} cases · {features.height:,} rows · "
          f"{len(catalog):,} features ({n_stream:,} stream) → {out}")
    return out
