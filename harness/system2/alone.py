"""System 2 alone: the LLM reads one patient's record and returns class probabilities.

    python -m harness.system2.alone --config experiments/configs/rhabdo_dx_v31_auroc.yaml --out <dir> [--limit 500]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl

from harness.system2.calls import chat_robust, read_responses, usage_begin, usage_take, usage_total
from harness.system2.record import MAX_CHARS, STREAM_LADDER, serialize
from harness.system2.sample import features_of, sealed_cases, sealed_subsample
from harness.utils.types import positive_of
from harness.utils import llm
from harness.utils.config import load_config

PROMPT_VERSION = "plain"

_SYSTEM = ("You are an experienced attending physician. You will read the electronic-health-record for ONE patient. Your task is "
           "to give the diagnose for this case. Answer ONLY with the JSON object requested — no prose before or after it.")


def build_prompt(cfg, g: pl.DataFrame, mode: str) -> tuple[str, int]:
    """(user prompt, recent values kept per feature; 0 in compact mode).

    Mode recent15 keeps the 15 most recent values per feature. If the prompt is longer than MAX_CHARS, it keeps the next
    number in STREAM_LADDER; the last number is used even if the prompt is still too long."""
    decisions = list(cfg.cohort.decisions)
    head = (f"TASK: {cfg.cohort.label_def}\n"
            f"Index time: {cfg.cohort.index_def}\n"
            f"Allowed decisions: {decisions}\n"
            + "Below are ALL non-missing features recorded for this patient, each with when it was observed relative to "
            "the decision time t0 (observations may fall shortly after t0 only when the task's observation window allows it). "
            "Features are named '<domain>: <concept>'; some concepts are raw MIMIC-IV itemids or ICD-9 codes. "
            "'[count]' features are occurrence counts, '[time_since]' features are days since the most recent occurrence, "
            "'[time_since_first]' days since the first.\n\n"
            "Respond with exactly one JSON object of the form\n"
            '{"probabilities": {' + ", ".join(f'"{d}": <0-1>' for d in decisions) + '}, '
            '"decision": "<one of the allowed decisions>", "rationale": "<at most 40 words>"}\n'
            "Probabilities must sum to 1.\n\n=== PATIENT DATA ===\n")
    ladder = STREAM_LADDER if mode == "recent15" else [0]
    for n in ladder:
        body = serialize(g, mode, n)
        if len(head) + len(body) <= MAX_CHARS[mode] or n == ladder[-1]:
            return head + body, n
    return head + body, ladder[-1]


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse(text: str, decisions: list[str]) -> dict | None:
    m = _JSON_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        probs = {d: float(obj["probabilities"].get(d, 0.0)) for d in decisions}
    except Exception:
        return None
    s = sum(max(p, 0.0) for p in probs.values())
    if s <= 0:
        return None
    probs = {d: max(p, 0.0) / s for d, p in probs.items()}
    return {"probabilities": probs, "decision": obj.get("decision"), "rationale": obj.get("rationale")}

def metrics(rows: list[dict], decisions: list[str]) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
    y = np.array([decisions.index(r["label"]) for r in rows])
    P = np.array([[r["probabilities"][d] for d in decisions] for r in rows])
    pred = P.argmax(1)
    out = {"n": len(rows), "sealed_bacc": round(float(balanced_accuracy_score(y, pred)), 4)}
    try:
        if len(decisions) == 2:
            out["sealed_auroc"] = round(float(roc_auc_score(y, P[:, 1])), 4)
            out["sealed_auprc"] = round(float(average_precision_score(y, P[:, 1])), 4)
        else:
            out["sealed_auroc"] = round(float(roc_auc_score(y, P, multi_class="ovr", average="macro")), 4)
            out["sealed_auprc"] = round(float(np.mean([average_precision_score(y == i, P[:, i])
                                                       for i in range(len(decisions)) if (y == i).any()])), 4)
            out["auroc_average"] = "macro_ovr"
    except ValueError as e:                       # a class is absent
        out["sealed_auroc"] = out["sealed_auprc"] = None; out["metric_note"] = str(e)[:120]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="System 2 alone: the LLM reads one patient's full record and returns class probabilities")
    ap.add_argument("--config", required=True, help="task config (its cohort.dataset_dir is read)")
    ap.add_argument("--out", required=True, help="output dir: responses.jsonl, result.json, prompt_example.txt")
    ap.add_argument("--model", default="", help="LLM of System 2; default: `model` of the config, then llm.DEFAULT_MODEL")
    ap.add_argument("--mode", default="compact", choices=["compact", "recent15"])
    ap.add_argument("--limit", type=int, default=0, help="read N sealed cases, for a binary task up to half of them positive; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    system = _SYSTEM
    cfg = load_config(a.config)
    model = llm.resolve_model(a.model or cfg.model)
    D = Path(cfg.cohort.dataset_dir)
    decisions = list(cfg.cohort.decisions)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp_path = out_dir / "responses.jsonl"

    cases = sealed_cases(cfg)
    labels = dict(zip(cases["case_id"], cases["label"]))
    ids = sealed_subsample(cases["case_id"].to_list(), labels, decisions, a.limit, a.seed)
    feats = features_of(D, ids)
    done = read_responses(resp_path, model)
    todo = [c for c in ids if c not in done]
    print(f"[system2.alone] {cfg.name} mode={a.mode} sealed={len(ids)} cached={len(done)} todo={len(todo)} "
          f"model={model} out={out_dir}")

    lock = threading.Lock(); example_written = (out_dir / "prompt_example.txt").exists()
    llm.reset_cost()

    def work(cid: str) -> dict:
        nonlocal example_written
        g = feats.filter(pl.col("case_id") == cid)
        prompt, n_recent = build_prompt(cfg, g, a.mode)
        t0 = time.perf_counter()
        usage_begin()
        text = chat_robust(system, prompt, label="system2_alone", model=model)
        parsed = parse(text, decisions)
        if parsed is None:                        # one retry
            text = chat_robust(system, prompt + "\n\nYour previous answer was not valid JSON. Output ONLY the JSON object.",
                               label="system2_alone", model=model)
            parsed = parse(text, decisions)
        rec = {"case_id": cid, "label": labels[cid], "model": model, "n_feature_rows": g.height,
               "n_features": int(g["feature_name"].n_unique()), "n_recent": n_recent,
               "prompt_chars": len(prompt), "latency_s": round(time.perf_counter() - t0, 1), "usage": usage_take(),
               "raw": text, "parsed": parsed is not None,
               "probabilities": parsed["probabilities"] if parsed else {d: 1.0 / len(decisions) for d in decisions},
               "decision": parsed["decision"] if parsed else None, "rationale": parsed["rationale"] if parsed else None}
        with lock:
            with open(resp_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not example_written:
                (out_dir / "prompt_example.txt").write_text(f"### SYSTEM\n{system}\n\n### USER\n{prompt}\n\n### RESPONSE\n{text}\n")
                example_written = True
        return rec

    if todo:
        llm.make_client(model)        # a missing key stops here
    with ThreadPoolExecutor(max_workers=a.workers) as tp:
        futs = [tp.submit(work, c) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); done[r["case_id"]] = r
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} done · last: {r['case_id']} label={r['label']} "
                      f"decision={r['decision']} parsed={r['parsed']} chars={r['prompt_chars']:,}", flush=True)

    rows = [done[c] for c in ids if c in done]
    res = {"method": f"system2-alone-{PROMPT_VERSION}-{a.mode}", "name": cfg.name, "model": model,
           "serialization": a.mode, "decisions": decisions, **metrics(rows, decisions),
           "parse_failures": sum(1 for r in rows if not r["parsed"]),
           "label_dist": {d: sum(1 for r in rows if r["label"] == d) for d in decisions},
           "prompt_chars": {"median": int(np.median([r["prompt_chars"] for r in rows])),
                            "p90": int(np.percentile([r["prompt_chars"] for r in rows], 90)),
                            "max": int(max(r["prompt_chars"] for r in rows))},
           "usage_this_session": llm.cost_summary()["total"], "usage_recorded": usage_total(rows),
           "limit": a.limit, "seed": a.seed,
           "prompt_template_sha": hashlib.sha256((system + build_prompt(cfg, feats.head(0), a.mode)[0]).encode()).hexdigest()[:12],
           "dataset": str(D), "time": time.strftime("%Y-%m-%d %H:%M")}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("name", "method", "n", "sealed_bacc", "sealed_auroc", "sealed_auprc",
                                           "parse_failures", "prompt_chars", "usage_this_session")}, indent=1))


if __name__ == "__main__":
    main()
