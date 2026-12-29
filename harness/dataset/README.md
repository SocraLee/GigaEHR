# Datasets

The builders in `data_adaptors/` turn MIMIC-IV or EHRSHOT into the dataset of one task. Run all commands from the root
of the repository.

## Source Data

| Data | Default folder | Set with |
| :--- | :--- | :--- |
| MIMIC-IV 3.1 as a meds_reader database | `data/mimic_3.1_meds_reader` | `cohort.meds_db` in the config |
| MIMIC-IV 3.1 CSV files, unzipped: the `hosp` folder, with `icu` next to it | `data/mimiciv/3.1/hosp` | `GIGAEHR_MIMIC_DICT_HOSP`, and `cohort.raw_mimic` in the config |
| EHRSHOT release and [concept tables](../../vocabulary/README.md) | `data/ehrshot` | `GIGAEHR_EHRSHOT_DIR` |

To get the meds_reader database, convert MIMIC-IV to MEDS with
[MIMIC_IV_MEDS](https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS) and run:

```Shell
meds_reader_convert <MEDS folder> data/mimic_3.1_meds_reader --num_threads 16
```

The EHRSHOT folder must contain `EHRSHOT_ASSETS.zip`, `EHRSHOT_MEDS/` and `omop_meds/meds_parquet_omop_ehrshot/`.

## MIMIC-IV

Copy `experiments/configs/rhabdo_dx_v31_auroc.yaml` and change `name`, `dataset_dir`, `index_def`, `label_def` and the
values below.

| Task | `disease` | `decisions` | `obs_window_h` | `label_window_h` | `year_include` |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Diagnosis | `pancreatitis`, `dka`, `rhabdo`, `apap`, `dic` | `[NEG, POS]` | 24 | 24 | `[]` |
| Diagnosis | `sbp`, `hyperpara` | `[NEG, POS]` | 72 | 72 | `[]` |
| AMI diagnosis | `ami` | `[NEG, POS]` | 24 | 24 | `["2017 - 2019"]` |
| Heparin dosing | `heparin` | `[DOWN, SAME, UP]` | 0 | 12 | `[]` |
| Vancomycin dosing | `vanco_dose` | `[DOWN, SAME, UP]` | 0 | 72 | `["2011 - 2013", "2014 - 2016", "2017 - 2019"]` |
| Prognosis | `hyperlipidemia`, `acutemi`, `pancan` | `[negative, positive]` | 0 | not used | `[]` |

Diagnosis:

```Shell
python -m harness.dataset.data_adaptors.mimic.diagnosis --config <config> --out <dataset folder> \
    --neg-ratio 4 --exclude-admission-types "SURGICAL SAME DAY ADMISSION,ELECTIVE"
```

AMI diagnosis, with `raw_mimic` set to the `hosp` folder:

```Shell
python -m harness.dataset.data_adaptors.mimic.csv_cohort_dataset --config <config> --out <source folder>
python -m harness.dataset.data_adaptors.mimic.diagnosis_realign --src-dataset <source folder> \
    --out-dataset <dataset folder> --task <task name> --disease ami
```

Heparin and vancomycin dosing, with `raw_mimic` set to the `hosp` folder:

```Shell
python -m harness.dataset.data_adaptors.mimic.csv_cohort_dataset --config <config> --out <dataset folder>
```

Prognosis, with `recall_strategies`, `context_top_n` and `context_min_support` copied from the EHRSHOT example config:

```Shell
python -m harness.dataset.data_adaptors.mimic.prognosis --config <config> --out <dataset folder>
```

## EHRSHOT

Copy `experiments/configs/ehrshot_lab_anemia_k16.yaml` and change `name`, `disease`, `dataset_dir` and `label_def`. The
number of shots is also stated in `label_def`.

```Shell
# k shots per class, or all training data with --k full
python -m harness.dataset.data_adaptors.ehrshot.benchmark --task <task> --k <k> --replicate 0 --out <dataset folder>

# at most 4,000 cases per class, for the lab tasks
python -m harness.dataset.data_adaptors.ehrshot.balanced --task <lab task> --out <dataset folder>
```

Tasks in the paper:

- `new_hypertension`, `new_hyperlipidemia`, `new_acutemi`, `new_pancan`, `new_celiac`, `new_lupus`
- `lab_anemia`, `lab_hyperkalemia`, `lab_hypoglycemia`, `lab_hyponatremia`, `lab_thrombocytopenia`

## Options

| Builder | Option | Meaning |
| :--- | :--- | :--- |
| `mimic.diagnosis` | `--neg-ratio R` | keep at most R negatives per positive outside the test set |
| | `--pool-cap N` | keep at most N cases outside the test set |
| | `--exclude-admission-types` | admission types to leave out, separated by commas |
| | `--no-firewall` | keep the events of the index admission's own care |
| `mimic.diagnosis_realign` | `--exclude-admission-types` | as above; default: the two types of planned admissions |
| `mimic.prognosis` | `--neg-ratio R` | as above; default 4 |
| | `--max-per-patient N` | keep at most N discharges per patient; default 3 |
| `mimic.diagnosis`, `mimic.prognosis` | `--cohort-only` | print the cohort size and stop |
| `ehrshot.benchmark` | `--k` | 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128 or `full` |
| | `--replicate` | sample of the benchmark, 0 to 4 |
| | `--rebalance-dev` | with `--k full`: move training patients to validation until it has about half of the positives |
| | `--lookback-days N` | days of numeric measurements before the prediction time; default 365 |
| | `--finding` | finding to predict, for the task `chexpert` |
| `ehrshot.balanced` | `--k N` | largest number of cases per class; default 4000 |
| | `--seed` | sampling seed; default 42 |

## Format

A dataset is a folder with three files. To use your own data, write these files and set `cohort.dataset_dir` in the
config.

| File | Content |
| :--- | :--- |
| `cases.parquet` | one row per case: `patient_id`, `case_id`, `t0` (prediction time), `label`, `split` (`train`, `val` or `sealed`, the test set), `age`, `is_female` |
| `features.parquet` | one row per event: `case_id`, `feature_name`, `offset_d` (`t0` minus the event time, in days), `value`, `kind` (`observation` or `action`) |
| `feature_catalog.parquet` | optional, one row per feature: `feature_name`, `namespace`, `source_code`, `title`, `description`, `aliases`, `source_table` |
