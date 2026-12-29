# EHRSHOT concept tables

1. Download two bundles from [Athena](https://athena.ohdsi.org) and unzip them. Do not run the CPT4 step.

| bundle | release | vocabularies |
|---|---|---|
| main | v5.0 27-FEB-26 | SNOMED, LOINC, RxNorm, ICD10CM, ICD9Proc, HCPCS, CPT4 |
| icd | v5.0 29-AUG-26 | ICD9CM, ICD10PCS |

2. Build the tables with the environment of this repository:

```
python vocabulary/build_ehrshot.py --main <main bundle> --icd <icd bundle>
```

This writes `ehr_code_names.parquet`, `ehr_code_titles.parquet` and `ehr_rollup.parquet` to `$GIGAEHR_EHRSHOT_DIR` (default `data/ehrshot`).
