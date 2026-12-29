"""Cohorts read from the MIMIC-IV CSVs (AMI and celiac diagnosis, heparin titration, vancomycin dosing):
inclusion, t0, label and subject-level split."""
from __future__ import annotations

import random
from datetime import timedelta

import polars as pl



def _patients(cfg):
    pt = pl.read_csv(f"{cfg.cohort.raw_mimic}/patients.csv",
                     columns=["subject_id", "gender", "anchor_age", "anchor_year_group"])
    inc = getattr(cfg.cohort, "year_include", None)
    if inc:                                    # anchor_year_group values to keep
        pt = pt.filter(pl.col("anchor_year_group").is_in(list(inc)))
    else:
        pt = pt.filter(pl.col("anchor_year_group") != cfg.cohort.year_exclude_bucket)
    return pt


def _db_split(cfg):
    sp = pl.read_parquet(f"{cfg.cohort.meds_db}/metadata/subject_splits.parquet")
    SMAP = {"train": "train", "tuning": "val", "held_out": "sealed"}
    return {s: SMAP.get(v) for s, v in zip(sp["subject_id"].to_list(), sp["split"].to_list())}


def _scan_labs(cfg, itemids):
    """labevents rows with a numeric value: subject_id, itemid, charttime, valuenum."""
    return (pl.scan_csv(f"{cfg.cohort.raw_mimic}/labevents.csv",
                        schema_overrides={"itemid": pl.Int64, "valuenum": pl.Float64},
                        infer_schema_length=0)
            .select("subject_id", "itemid", "charttime", "valuenum")
            .filter(pl.col("itemid").is_in(list(itemids)) & pl.col("valuenum").is_not_null())
            .with_columns(pl.col("subject_id").cast(pl.Int64),
                          pl.col("charttime").str.to_datetime(strict=False))
            .collect())


def _scan_prescriptions(cfg, drug_exact, routes=("IV",)):
    """Orders in mg of one exact drug name: subject_id, t, tstop, dose (mg), freq (doses per day), tdd (mg per day)."""
    return (pl.scan_csv(f"{cfg.cohort.raw_mimic}/prescriptions.csv", infer_schema_length=0)
            .select("subject_id", "drug", "route", "starttime", "stoptime",
                    "dose_val_rx", "dose_unit_rx", "doses_per_24_hrs")
            .filter((pl.col("drug") == drug_exact) & (pl.col("route").is_in(list(routes))) &
                    (pl.col("dose_unit_rx") == "mg"))
            .with_columns(pl.col("subject_id").cast(pl.Int64),
                          pl.col("starttime").str.to_datetime(strict=False).alias("t"),
                          pl.col("stoptime").str.to_datetime(strict=False).alias("tstop"),
                          pl.col("dose_val_rx").cast(pl.Float64, strict=False).alias("dose"),
                          pl.col("doses_per_24_hrs").cast(pl.Float64, strict=False).alias("freq"))
            .filter((pl.col("dose") > 0) & (pl.col("freq") > 0))
            .with_columns((pl.col("dose") * pl.col("freq")).alias("tdd"))
            .select("subject_id", "t", "tstop", "dose", "freq", "tdd")
            .collect())


def _feat_at_t0(labs, t0, itemids, lookback_h=24):
    """{subject_id: last value of the given itemids in [t0 - lookback_h, t0]}"""
    j = (labs.filter(pl.col("itemid").is_in(itemids)).join(t0, on="subject_id")
         .filter((pl.col("charttime") <= pl.col("t0")) &
                 (pl.col("charttime") >= pl.col("t0") - pl.duration(hours=lookback_h)))
         .sort("charttime").group_by("subject_id").agg(pl.col("valuenum").last()))
    return dict(zip(j["subject_id"].to_list(), j["valuenum"].to_list()))


_VANCO_LEVEL = [51009]


# icd: ICD-10 and ICD-9 prefixes of the label; index: lab itemids that define the cohort
_DX = {
    "celiac": {"icd": ["K900", "5790"], "index": [50996, 50870]},
    "ami": {"icd": ["I21", "I22", "410"], "index": [51003, 51002, 52642]},
}


def _dx_spec(disease):
    return next((s for pref, s in _DX.items() if disease.startswith(pref)), None)


def _extract_diagnosis(cfg) -> pl.DataFrame:
    """One row per admission with an index lab in the first W hours; t0 = admittime.

    POS if that admission carries a label ICD code, else NEG.
    """
    spec = _dx_spec(cfg.cohort.disease.lower())
    W = cfg.cohort.label_window_h or 24
    pt = _patients(cfg)
    valid = set(pt["subject_id"].to_list())
    age = dict(zip(pt["subject_id"].to_list(), pt["anchor_age"].to_list()))
    sex = dict(zip(pt["subject_id"].to_list(), pt["gender"].to_list()))
    adm = (pl.scan_csv(f"{cfg.cohort.raw_mimic}/admissions.csv", infer_schema_length=0)
           .select("subject_id", "hadm_id", "admittime")
           .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("hadm_id").cast(pl.Int64),
                         pl.col("admittime").str.to_datetime(strict=False))
           .filter(pl.col("subject_id").is_in(list(valid))).collect())
    # admissions with an index lab in [admittime, admittime + W]
    idx = (pl.scan_csv(f"{cfg.cohort.raw_mimic}/labevents.csv",
                       schema_overrides={"itemid": pl.Int64}, infer_schema_length=0)
           .select("hadm_id", "itemid", "charttime")
           .filter(pl.col("itemid").is_in(spec["index"]))
           .with_columns(pl.col("hadm_id").cast(pl.Int64, strict=False),
                         pl.col("charttime").str.to_datetime(strict=False)).collect())
    worked = set(idx.join(adm, on="hadm_id")
                 .filter((pl.col("charttime") >= pl.col("admittime")) &
                         (pl.col("charttime") <= pl.col("admittime") + pl.duration(hours=W)))
                 ["hadm_id"].to_list())
    dx = (pl.scan_csv(f"{cfg.cohort.raw_mimic}/diagnoses_icd.csv", infer_schema_length=0)
          .select("hadm_id", "icd_code")
          .filter(pl.any_horizontal([pl.col("icd_code").str.starts_with(p) for p in spec["icd"]]))
          .with_columns(pl.col("hadm_id").cast(pl.Int64, strict=False)).collect())
    pos_hadm = set(dx["hadm_id"].to_list())
    rows = []
    for r in adm.iter_rows(named=True):
        hadm, sid = r["hadm_id"], r["subject_id"]
        if hadm not in worked or _DBSPLIT.get(sid) is None:
            continue
        rows.append({"subject_id": sid, "hadm_id": hadm, "db_split": _DBSPLIT.get(sid),
                     "label": "POS" if hadm in pos_hadm else "NEG", "prediction_time": r["admittime"],
                     "age": float(age[sid]) if age.get(sid) is not None else None,
                     "is_female": sex.get(sid) == "F"})
    return pl.DataFrame(rows)


def _extract_vancomycin_dose(cfg) -> pl.DataFrame:
    """One row per subject; t0 = first vancomycin level.

    The label compares the total daily dose (mg per day) of the last order before t0 with that of the first order in
    [t0, t0 + label_window_h]: UP or DOWN beyond 10%, else SAME. Without a new order the label is SAME if the last
    order runs more than 24 h past t0, else STOP. Subjects without an order before t0 are left out.
    """
    pt = _patients(cfg)
    valid = set(pt["subject_id"].to_list())
    age = dict(zip(pt["subject_id"].to_list(), pt["anchor_age"].to_list()))
    sex = dict(zip(pt["subject_id"].to_list(), pt["gender"].to_list()))
    labs = _scan_labs(cfg, _VANCO_LEVEL + [50912, 51006]).filter(pl.col("subject_id").is_in(list(valid)))
    rx = _scan_prescriptions(cfg, "Vancomycin").filter(pl.col("subject_id").is_in(list(valid)))
    dosers = set(rx["subject_id"].to_list())
    lvl = labs.filter(pl.col("itemid").is_in(_VANCO_LEVEL) & pl.col("subject_id").is_in(list(dosers)))
    t0 = lvl.sort("charttime").group_by("subject_id").agg(pl.col("charttime").first().alias("t0"))
    t0map = dict(zip(t0["subject_id"].to_list(), t0["t0"].to_list()))
    level_val = _feat_at_t0(labs, t0, _VANCO_LEVEL, lookback_h=6)
    creat = _feat_at_t0(labs, t0, [50912]); bun = _feat_at_t0(labs, t0, [51006])
    wh = cfg.cohort.label_window_h or 72
    tol = 0.1                                        # relative dose change still counted as SAME
    by_sid: dict = {}                                # subject_id -> [(t, tstop, tdd)]
    for sid, t, tstop, tdd in zip(rx["subject_id"].to_list(), rx["t"].to_list(),
                                  rx["tstop"].to_list(), rx["tdd"].to_list()):
        by_sid.setdefault(sid, []).append((t, tstop, tdd))
    rows = []
    for sid in t0["subject_id"].to_list():
        t0v = t0map[sid]
        orders = sorted(by_sid.get(sid, []), key=lambda o: o[0])
        before = [o for o in orders if o[0] is not None and o[0] < t0v]
        if not before:
            continue
        tdd_before = before[-1][2]; stop_before = before[-1][1]
        nxt = [o for o in orders if o[0] is not None and t0v <= o[0] <= t0v + timedelta(hours=wh)]
        if nxt:
            tdd_after = nxt[0][2]
            r = tdd_after / tdd_before if tdd_before else 1.0
            label = "UP" if r > 1 + tol else "DOWN" if r < 1 - tol else "SAME"
        else:
            cont = stop_before is not None and stop_before > t0v + timedelta(hours=24)
            label = "SAME" if cont else "STOP"
        lv = level_val.get(sid)
        if lv is not None and lv > 100:              # implausible level, set to missing
            lv = None
        rows.append({"subject_id": sid, "db_split": _DBSPLIT.get(sid), "label": label,
                     "prediction_time": t0v,
                     "vanco_level": lv, "current_tdd": tdd_before,
                     "current_dose": before[-1][2], "creatinine": creat.get(sid), "bun": bun.get(sid),
                     "age": float(age[sid]) if age.get(sid) is not None else None,
                     "is_female": sex.get(sid) == "F"})
    return pl.DataFrame(rows)


# heparin sodium infusion, units per hour
_HEP_DRIP = [225152]


def _scan_infusion(cfg, itemids):
    """inputevents rows with rate > 0: subject_id, itemid, t, rate."""
    icu = cfg.cohort.raw_mimic.rsplit("/", 1)[0] + "/icu"
    return (pl.scan_csv(f"{icu}/inputevents.csv", schema_overrides={"itemid": pl.Int64}, infer_schema_length=0)
            .select("subject_id", "itemid", "starttime", "rate")
            .filter(pl.col("itemid").is_in(list(itemids)))
            .with_columns(pl.col("subject_id").cast(pl.Int64),
                          pl.col("starttime").str.to_datetime(strict=False).alias("t"),
                          pl.col("rate").cast(pl.Float64, strict=False))
            .filter(pl.col("rate") > 0).select("subject_id", "itemid", "t", "rate").collect())


def _labs_by_subject(cfg, itemids, valid):
    """{subject_id: {itemid: [(charttime, valuenum)]}}, sorted by time."""
    df = _scan_labs(cfg, itemids).filter(pl.col("subject_id").is_in(list(valid)))
    by: dict = {}
    for sid, it, ct, v in zip(df["subject_id"].to_list(), df["itemid"].to_list(),
                              df["charttime"].to_list(), df["valuenum"].to_list()):
        if v is None or ct is None:
            continue
        by.setdefault(sid, {}).setdefault(it, []).append((ct, v))
    for sid in by:
        for it in by[sid]:
            by[sid][it].sort()
    return by


def _last_at(bys, itemids, t0, lookback_h=24):
    """Last value of the given itemids in [t0 - lookback_h, t0] for one subject, or None."""
    best = None
    for it in itemids:
        for ct, v in bys.get(it, []):
            if t0 - timedelta(hours=lookback_h) <= ct <= t0 and (best is None or ct > best[0]):
                best = (ct, v)
    return best[1] if best else None


def _demog(cfg):
    pt = _patients(cfg)
    return (set(pt["subject_id"].to_list()),
            dict(zip(pt["subject_id"].to_list(), pt["anchor_age"].to_list())),
            dict(zip(pt["subject_id"].to_list(), pt["gender"].to_list())))


def _rate_change(seq, t0, wh, up=0.15):
    """(label, current rate) from seq = [(time, rate)], or (None, None) without a rate before t0.

    current = last rate before t0, next = first rate in [t0, t0 + wh hours]: UP or DOWN beyond the relative
    change `up`, else SAME; STOP if no rate is recorded in the window.
    """
    cur = [r for (t, r) in seq if t < t0]
    if not cur:
        return None, None
    c = cur[-1]
    nxt = [r for (t, r) in seq if t0 <= t <= t0 + timedelta(hours=wh)]
    if not nxt:
        return "STOP", c
    n = nxt[0]
    return ("UP" if n > c * (1 + up) else "DOWN" if n < c * (1 - up) else "SAME"), c


def _extract_titration(cfg, drip_items, idx_lab, rate_name, extra):
    """One row per subject; t0 = first `idx_lab` result at or after the start of the infusion; label from `_rate_change`.

    extra: {feature name: (itemids, look-back in hours)}.
    """
    valid, age, sex = _demog(cfg)
    drip = _scan_infusion(cfg, drip_items)
    drip_by: dict = {}
    for sid, t, r in zip(drip["subject_id"].to_list(), drip["t"].to_list(), drip["rate"].to_list()):
        if sid in valid:
            drip_by.setdefault(sid, []).append((t, r))
    for sid in drip_by:
        drip_by[sid].sort()
    lab_ids = list(idx_lab) + [i for ids, _ in extra.values() for i in ids]
    bys = _labs_by_subject(cfg, lab_ids, set(drip_by))
    wh = cfg.cohort.label_window_h or 12
    rows = []
    for sid, seq in drip_by.items():
        start = seq[0][0]
        idx_pts = sorted(ct for it in idx_lab for ct, _ in bys.get(sid, {}).get(it, []) if ct >= start)
        if not idx_pts:
            continue
        t0 = idx_pts[0]
        label, cur_rate = _rate_change(seq, t0, wh)
        if label is None:
            continue
        feats = {rate_name: cur_rate}
        for fn, (ids, lb) in extra.items():
            feats[fn] = _last_at(bys.get(sid, {}), ids, t0, lb)
        rows.append({"subject_id": sid, "db_split": _DBSPLIT.get(sid), "label": label,
                     "prediction_time": t0, **feats,
                     "age": float(age[sid]) if age.get(sid) is not None else None,
                     "is_female": sex.get(sid) == "F"})
    return pl.DataFrame(rows)


def _extract_heparin_titration(cfg) -> pl.DataFrame:
    return _extract_titration(cfg, _HEP_DRIP, [51275], "heparin_rate",
                              {"aptt": ([51275], 6), "creatinine": ([50912], 24), "platelet": ([51265], 24)})


_DBSPLIT: dict = {}


def _extract_cohort(cfg) -> pl.DataFrame:
    global _DBSPLIT
    _DBSPLIT = _db_split(cfg)
    disease = cfg.cohort.disease.lower()
    if disease.startswith("vanco_dose") or disease.startswith("vancodose"):
        return _extract_vancomycin_dose(cfg)
    if disease.startswith("heparin"):
        return _extract_heparin_titration(cfg)
    if disease in _DX:
        return _extract_diagnosis(cfg)
    raise ValueError(
        f"unsupported cohort {cfg.cohort.disease!r}; supported tasks are ami, celiac, "
        "heparin, and vanco_dose"
    )


def _uniform_split(df: pl.DataFrame, cfg) -> pl.DataFrame:
    """Class-balanced split: k = min(40, m // 3) cases per class to val and to sealed and m - 2k to train,
    with m the size of the rarest class. Surplus cases of the other classes are dropped."""
    rng = random.Random(cfg.split.seed)
    by: dict = {}
    for sid, lab in zip(df["subject_id"].to_list(), df["label"].to_list()):
        by.setdefault(lab, []).append(sid)
    m = min(len(v) for v in by.values())
    k = min(40, m // 3)
    tr = m - 2 * k
    assign = {}
    for lab, sids in by.items():
        s = sorted(sids); rng.shuffle(s)
        for i in range(k):
            assign[s[i]] = "val"
        for i in range(k, 2 * k):
            assign[s[i]] = "sealed"
        for i in range(2 * k, 2 * k + tr):
            assign[s[i]] = "train"
    return df.filter(pl.col("subject_id").is_in(list(assign))).with_columns(
        pl.col("subject_id").replace_strict(assign).alias("split"))


def _rebalance_train_val(df: pl.DataFrame, cfg) -> pl.DataFrame:
    """Keep the database's held_out split as sealed; pool its train and tuning subjects and split them 1:1 into
    train and val, stratified by label (the database's own ratio is 80:10:10)."""
    rng = random.Random(cfg.split.seed)
    assign = {sid: "sealed" for sid, sp in
              zip(df["subject_id"].to_list(), df["split"].to_list()) if sp == "sealed"}
    by: dict = {}
    pool = df.filter(pl.col("split") != "sealed")
    for sid, lab in zip(pool["subject_id"].to_list(), pool["label"].to_list()):
        by.setdefault(lab, []).append(sid)
    for lab, sids in by.items():
        s = sorted(sids); rng.shuffle(s)
        half = len(s) // 2
        for i, sid in enumerate(s):
            assign[sid] = "val" if i < half else "train"
    return df.with_columns(pl.col("subject_id").replace_strict(assign).alias("split"))


def _assign_split(df: pl.DataFrame, cfg) -> pl.DataFrame:
    if cfg.split.kind == "uniform":
        return _uniform_split(df, cfg)
    if cfg.split.kind == "predefined":
        df = df.filter(pl.col("db_split").is_not_null()).rename({"db_split": "split"})
        return _rebalance_train_val(df, cfg)
    # random, subject-level, seeded
    ids = sorted(df["subject_id"].to_list())
    rng = random.Random(cfg.split.seed); rng.shuffle(ids)
    n = len(ids); ns = int(n * cfg.split.sealed_frac); nv = int(n * cfg.split.val_frac)
    assign = {}
    for i, sid in enumerate(ids):
        assign[sid] = "sealed" if i < ns else "val" if i < ns + nv else "train"
    return df.with_columns(pl.col("subject_id").replace_strict(assign).alias("split"))


# diseases whose label codes are removed from the inputs; for the others (AMI) earlier label codes stay in
_CHRONIC_DX = ("celiac",)


def label_equivalent_icd(cfg) -> tuple:
    """Label ICD prefixes to remove from the inputs: those of a chronic disease, else ()."""
    d = cfg.cohort.disease.lower()
    if not d.startswith(_CHRONIC_DX):
        return ()
    spec = _dx_spec(d)
    return tuple(spec["icd"]) if spec else ()
