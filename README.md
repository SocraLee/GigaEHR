# GigaEHR: Self-evolution of general-purpose language models through electronic health records

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

GigaEHR lets a general-purpose large language model (LLM) evolve through electronic health records (EHRs). The LLM
starts with general medical knowledge and improves on a clinical task by learning from real patients without updating
its weights.

The LLM proposes clinical decision rules, tests them on patients with known outcomes, studies the errors and revises the
rules. The rules that remain form a clinical decision system, which people can read and audit.

The LLM then uses what it has learned in two ways. For one, the clinical decision system can make the prediction by
itself, without LLM calls. For the other, the decision system can guide the LLM with the local cohort information.

GigaEHR can also integrate pathology slides through [PRISM2](services/prism2/README.md).

## Install

```Shell
conda env create -f environment.yml
conda activate gigaehr
```

Run all commands from the root of the repository.

## LLM Access

GigaEHR works with any OpenAI-compatible endpoint. Set `_ENDPOINT` and `DEFAULT_MODEL` in `harness/utils/llm.py`, then
set your API key:

```Shell
export GIGAEHR_LLM_KEY=<your key>
```

## Data Preparation

[MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [EHRSHOT](https://ehrshot.stanford.edu) need credentialed
access under their own data use agreements.

Rhabdomyolysis diagnosis on MIMIC-IV:

```Shell
python -m harness.dataset.data_adaptors.mimic.diagnosis \
    --config experiments/configs/rhabdo_dx_v31_auroc.yaml \
    --out experiments/cache/dataset_v31_rhabdo_dx \
    --neg-ratio 4 --exclude-admission-types "SURGICAL SAME DAY ADMISSION,ELECTIVE"
```

Anemia prediction on EHRSHOT with 16 shots:

```Shell
python -m harness.dataset.data_adaptors.ehrshot.benchmark \
    --task lab_anemia --k 16 --replicate 0 --out data/ehrshot/dataset/ehrshot_lab_anemia_k16
```

See [harness/dataset/README.md](harness/dataset/README.md) for the data folders, the other tasks and all options.

## Running GigaEHR

### GigaEHR clinical decision system (System 1)

```Shell
python experiments/run.py experiments/configs/rhabdo_dx_v31_auroc.yaml
```

The results are saved in `experiments/runs/<git tag>+<model>/<task>/<time>/gigaehr/`:

- `pi_final.json`: the clinical decision system, stored as a decision graph
- `features.json`: the features created during the search and used by the graph
- `ledger.jsonl`: the edits tried during the search and their outcomes
- `conversations.jsonl`: the prompts and replies of the LLM

### GigaEHR-guided LLM (System 2)

```Shell
# LLM alone
python -m harness.system2.alone --config experiments/configs/rhabdo_dx_v31_auroc.yaml \
    --out <output folder> --limit 500

# LLM guided by the clinical decision system (binary tasks without slides)
python -m harness.system2.guided --config experiments/configs/rhabdo_dx_v31_auroc.yaml \
    --run <run folder of the clinical decision system> --out <output folder> --limit 500
```

`--limit 500` evaluates 500 test cases, up to half of them positive. Without it, all test cases are used. `--model`
selects another LLM. `guided.py` also takes `--notes`, a file that explains what missing values mean, such as those in
`experiments/notes/`.

## Repository Structure

```
harness/
  dataset/          dataset loader and the MIMIC-IV and EHRSHOT builders
  engine/           decision graph, edits and evaluation
  method/           clinical decision system: LLM experts and the search
  system2/          GigaEHR-guided LLM: alone.py and guided.py
  utils/            config loader and LLM client
experiments/        run script, run monitor, example configs and notes
vocabulary/         EHRSHOT concept tables
services/prism2/    PRISM2 service for pathology slides
```

## Intended Use

The code is intended for research and for reproducing the results of the paper. It is not intended for clinical care or
clinical decision-making.

## Acknowledgements

We thank the authors of MIMIC-IV, EHRSHOT, meds_reader and PRISM2.

## License

GigaEHR is released under the [MIT License](LICENSE).
