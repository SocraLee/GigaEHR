"""Curation constants of the MIMIC-IV adaptor, used by `meds_events.py`."""
from __future__ import annotations

# `d_items.category` values left out of the feature pool (nursing and administrative documentation)
CHART_CATEGORY_BLOCKLIST = frozenset({
    "Care Plans",
    "Restraint/Support Systems",
    "MD Progress Note",
    "OT Notes",
    "Pastoral Care Note",
    "Generic Proc Note",
    "Triggers Note",
    "RNTriggerNote",
    "Family Mtg Note",
    "Case Management",
    "SBNET",
    "Adm History/FHPA",
})

# text features: one-hot over the K most frequent train values, the rest go to OTHER_CATEGORY
CATEGORICAL_TOP_K = 8
OTHER_CATEGORY = "<other>"

# a text-valued code is numeric (or a blood pressure) when at least this fraction of its train values parse as one
NUMERIC_PARSE_MIN_FRACTION = 0.90
# "110/70" -> two numeric features, systolic and diastolic
BLOOD_PRESSURE_SPLIT = True

# look-back before t0 in days; None = full record
LOOKBACK_DAYS = {
    "measurement": 300,   # labs, vitals, infusions and all other families
    "history": None,      # diagnosis, procedure, drg, medication, care
}

# replace streams of events without a value by count, time since last and time since first
AGGREGATE_VALUELESS_STREAMS = True

# MEDS medication codes: MEDICATION//<drug>//<status> (EMAR) or MEDICATION//START|STOP//<drug>
MEDICATION_ORDER_VERBS = frozenset({"START", "STOP"})
# only recorded in build_meta.json: no status feature is built, and EMAR events of any status
# ("Administered", "Not Given", ...) count as an event of the drug
MEDICATION_STATUS_AS_FEATURE = True


def chart_category_allowed(category: str | None) -> bool:
    """False if the category is in CHART_CATEGORY_BLOCKLIST."""
    return (category or "") not in CHART_CATEGORY_BLOCKLIST
