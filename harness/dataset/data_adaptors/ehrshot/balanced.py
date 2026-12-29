"""EHRSHOT dataset with class-balanced train and validation sets (setting "bal<K>").

This is not EHRSHOT's full setting. The official patient splits are kept (train, tuning = val, held_out = sealed) and the
sealed split is used whole. In train and in tuning, label rows are sampled without replacement: at most K positives and
the same number of negatives.

    python -m harness.dataset.data_adaptors.ehrshot.balanced --task lab_anemia --out data/ehrshot/dataset/ehrshot_lab_anemia_bal4000 [--k 4000] [--seed 42]

Writes the dataset directory and `<out>.sampling.json` with the counts per split.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path

from harness.dataset.data_adaptors.ehrshot import benchmark as E


def sample_split(task: str, split: str, k: int, rng: random.Random) -> tuple[list, dict]:
    rows = sorted(E._split_rows(task, E._subjects_in(E._read_splits(), split)), key=lambda r: (r[0], r[1]))
    pos = [r for r in rows if r[2] == "positive"]; neg = [r for r in rows if r[2] != "positive"]
    n = min(k, len(pos), len(neg))
    take = sorted(rng.sample(pos, n) + rng.sample(neg, n), key=lambda r: (r[0], r[1]))
    return take, {"split": split, "rows": len(rows), "pos": len(pos), "neg": len(neg), "k": k, "taken_per_class": n, "taken": len(take)}


def build(task: str, out: str, k: int, seed: int) -> None:
    rng = random.Random(seed)
    tr, f_tr = sample_split(task, "train", k, rng)
    va, f_va = sample_split(task, "tuning", k, rng)
    print(f"[balanced] {task} K={k} seed={seed}: train {f_tr} | val(tuning) {f_va}", flush=True)
    # write_dataset reads these rows in place of the k-shot sample
    E._read_canonical = lambda task_, k_, rep_, finding=None: (tr, va)
    t = time.time()
    E.write_dataset(task, out, k, replicate=0)
    side = {"task": task, "setting": f"bal{k}", "k_per_class": k, "seed": seed, "sampling_unit": "label row (dp), within the official patient-level split",
            "rule": "<= K positives and exactly as many negatives per split (strict 1:1); all positives if fewer than K; sealed = whole held_out",
            "train": f_tr, "val": f_va, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "build_s": round(time.time() - t)}
    Path(str(out) + ".sampling.json").write_text(json.dumps(side, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build(a.task, a.out, a.k, a.seed)
