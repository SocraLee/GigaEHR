"""Guided System 2: an LLM estimates one patient's risk with the help of System 1.

Input: the System 1 program as a skill, the patient's path through it, System 1's probability with its per-input
terms, and the full record. Output: a risk estimate between 0 and 1, used for ranking; the decision is that of System 1.

    python -m harness.system2.guided --config experiments/configs/rhabdo_dx_v31_auroc.yaml --run <System 1 run dir> --out <dir> \
        [--limit 500 --seed 0] [--notes experiments/notes/ami_dx.yaml]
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
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

from harness.system2.calls import chat_robust, read_responses, usage_begin, usage_take, usage_total
from harness.system2.program import DeliveredProgram
from harness.system2.record import MAX_CHARS, STREAM_LADDER, serialize
from harness.system2.sample import features_of, sealed_cases, sealed_subsample
from harness.utils.types import positive_of
from harness.system2.system1 import HeadTerms, boot_delta, fit_head, platt, platt_on_val
from harness.utils import llm
from harness.utils.config import load_config

_SYSTEM = (
    "You are an experienced attending physician. You will be shown (1) a decision-support skill that our hospital's ML "
    "modelling derived from our own records, (2) where ONE patient lands on that decision graph, (3) the hospital model's "
    "risk estimate for this patient, computed from the graph inputs only, and (4) the patient's full available record at the "
    "decision point. Your task is to CALIBRATE the model's risk estimate for THIS patient using the complete record. Answer in "
    "exactly the two-field format requested — nothing before or after it.")

LEGEND = ("Below are ALL non-missing features recorded for this patient, each with when it was observed relative to t0 "
          "(observations may fall shortly after t0 only when the task's observation window allows it). Features are named "
          "'<domain>: <concept>'; some concepts are raw MIMIC-IV itemids or ICD codes. '[count]' = occurrence count, "
          "'[time_since]' = days since the most recent occurrence, '[time_since_first]' = days since the first.\n\n")


def load_notes(path: str | None, refs) -> str:
    """Prompt text of a notes file: `lead`, and `items` of {inputs, meaning}. `refs`: the inputs the program reads."""
    if not path:
        return ""
    notes = yaml.safe_load(Path(path).read_text())
    unknown = sorted({n for item in notes["items"] for n in item["inputs"]} - set(refs))
    if unknown:
        raise SystemExit(f"{path} names inputs the program does not read: {unknown}")
    return ("=== NOTES ON VALUES WITHOUT A NUMBER (from an audit of how our data stores these inputs) ===\n" + notes["lead"].strip() + "\n"
            + "\n".join(f"- {', '.join(item['inputs'])}: {item['meaning'].strip()}" for item in notes["items"]) + "\n\n")


def build_prompt(d, skill: str, state_text: str, g: pl.DataFrame, mode: str, pos: str, base: float, terms: str,
                 notes: str = "") -> tuple[str, int]:
    """`base`: System 1's probability; `terms`: HeadTerms.text; `notes`: load_notes. Returns (prompt, values kept per stream)."""
    c = d.cfg.cohort
    head = (f"TASK: {c.label_def}\nIndex time: {c.index_def}\nAllowed decisions: {d.decisions}\n"
            f"The positive outcome is {pos}. Your answer is evaluated as a RANKING of patients by outcome, so be consistent "
            "across cases: the same evidence should move the estimate by the same amount.\n\n"
            "=== HOSPITAL SKILL: decision graph learned from our records ===\n" + skill.strip() + "\n\n"
            + notes +
            "=== THIS PATIENT ON THE DECISION GRAPH ===\n" + state_text + "\n\n"
            "=== HOSPITAL MODEL RISK ESTIMATE ===\n"
            f"P({pos}) = {base:.2f}  (source: a confidence model fitted on our training patients, conditioned on the route and the "
            "graph inputs above; it sees ONLY the graph inputs, not the rest of the record).\n"
            + terms + "\n"
            "Return a calibrated risk estimate between 0 and 1. Move it as far as this patient's nuances justify when the evidence is "
            "decisive; keep it close to the model's estimate when the record adds nothing.\n\n"
            + LEGEND +
            "Respond in exactly this format (two lines, nothing else):\n"
            f"CALIBRATED RISK ESTIMATE OF {pos}: <number with two decimals>\n"
            "EXPLANATION: <at most 100 words: the patient-specific nuances that moved the estimate, or why it stays>"
            "\n\n=== PATIENT DATA ===\n")
    ladder = STREAM_LADDER if mode == "recent15" else [0]
    for n in ladder:
        body = serialize(g, mode, n)
        if len(head) + len(body) <= MAX_CHARS[mode] or n == ladder[-1]:
            return head + body, n
    return head + body, ladder[-1]


_ESTIMATE_RE = re.compile(r"CALIBRATED\s+RISK\s+ESTIMATE\s+OF\s+\w+\s*[:：]\s*\**\s*"
                          r"((?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)[ \t*]*\r?$", re.I | re.M)


def parse(text: str) -> dict | None:
    """{"p_raw", "explanation"}; None unless the estimate line ends in a number between 0 and 1."""
    t = text or ""
    m = _ESTIMATE_RE.search(t)
    if not m or float(m.group(1)) > 1:
        return None
    e = re.search(r"EXPLANATION\s*[:：]\s*(.*)", t, re.I | re.S)
    return {"p_raw": float(m.group(1)), "explanation": (e.group(1).strip() if e else "")[:2000]}

def _rk(y, s):
    try:
        return {"auroc": round(float(roc_auc_score(y, s)), 4), "auprc": round(float(average_precision_score(y, s)), 4)}
    except ValueError as e:
        return {"auroc": None, "auprc": None, "note": str(e)[:80]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Guided System 2: the LLM refines System 1's probability, reading the full record")
    ap.add_argument("--config", required=True, help="task config (its cohort.dataset_dir is read)")
    ap.add_argument("--run", required=True, help="the System 1 run directory (pi_final.json, delivery_materialization.json, materializations/)")
    ap.add_argument("--out", required=True, help="output dir: responses.jsonl, result.json, prompt_example.txt")
    ap.add_argument("--notes", default="", help="yaml notes on what a missing value of an input means for this task")
    ap.add_argument("--model", default="", help="LLM of System 2; default: `model` of the config, then llm.DEFAULT_MODEL")
    ap.add_argument("--mode", default="compact", choices=["compact", "recent15"])
    ap.add_argument("--limit", type=int, default=0, help="read N sealed cases, up to half of them positive; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    model = llm.resolve_model(a.model or cfg.model)
    d = DeliveredProgram(cfg, cfg.cohort.dataset_dir, a.run)
    if len(d.decisions) != 2:
        raise SystemExit("guided System 2 handles binary tasks")
    system1_model = json.loads((d.run / "run_meta.json").read_text())["backbone"]
    pos = positive_of(d.decisions)
    skill = d.structured_skill()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp_path = out_dir / "responses.jsonl"

    cases = sealed_cases(cfg)
    labels = dict(zip(cases["case_id"], cases["label"]))
    ids = sealed_subsample(cases["case_id"].to_list(), labels, d.decisions, a.limit, a.seed)
    if any(d.split.get(c) != "sealed" for c in ids):
        raise SystemExit(f"{a.config} has sealed cases that are not among the sealed cases of {d.run}")
    feats = features_of(d.dataset_dir, ids)

    fitted, hid, hp, val_p, val_y, hmeta = fit_head(d, pos)
    platt_a, platt_b, hmeta["platt"] = platt_on_val(val_p, val_y)
    head_p = dict(zip(hid, hp))
    terms = HeadTerms(d, fitted, pos, platt_a, platt_b)
    notes = load_notes(a.notes, d.refs)

    done = read_responses(resp_path, model)
    todo = [c for c in ids if c not in done]
    print(f"[system2.guided] {cfg.name} sealed={len(ids)} cached={len(done)} todo={len(todo)} "
          f"model={model} run={d.run} head_C={hmeta['selected_c']} out={out_dir}")

    lock = threading.Lock(); example_written = (out_dir / "prompt_example.txt").exists()
    llm.reset_cost()

    def work(cid: str) -> dict:
        nonlocal example_written
        g = feats.filter(pl.col("case_id") == cid)
        st = d.case_state(cid)
        base = float(platt(head_p[cid], platt_a, platt_b))
        prompt, n_recent = build_prompt(d, skill, d.state_text(st), g, a.mode, pos, base, terms.text(cid, base), notes)
        t0 = time.perf_counter()
        usage_begin()
        text = chat_robust(_SYSTEM, prompt, label="system2_guided", model=model)
        parsed = parse(text)
        if parsed is None:
            text = chat_robust(_SYSTEM, prompt + "\n\nYour previous answer did not follow the requested format exactly. Reply again "
                               "using only the lines of the format.", label="system2_guided", model=model)
            parsed = parse(text)
        p_raw = parsed["p_raw"] if parsed else None
        p = p_raw if p_raw is not None else base
        rec = {"case_id": cid, "label": labels[cid], "model": model, "graph_decision": st["decision"], "graph_edge": st["edge"],
               "graph_edge_purity": {k: round(v, 3) for k, v in st["purity_probs"].items()}, "head_p": round(float(head_p[cid]), 4),
               "base": round(base, 4), "p_raw": p_raw, "p": round(p, 4), "n_feature_rows": g.height, "n_recent": n_recent,
               "prompt_chars": len(prompt), "latency_s": round(time.perf_counter() - t0, 1), "usage": usage_take(), "raw": text,
               "parsed": parsed is not None, "explanation": parsed["explanation"] if parsed else None}
        with lock:
            with open(resp_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not example_written:
                (out_dir / "prompt_example.txt").write_text(f"### SYSTEM\n{_SYSTEM}\n\n### USER\n{prompt}\n\n### RESPONSE\n{text}\n")
                example_written = True
        return rec

    if todo:
        llm.make_client(model)        # a missing key stops here
    with ThreadPoolExecutor(max_workers=a.workers) as tp:
        futs = [tp.submit(work, c) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); done[r["case_id"]] = r
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} · {r['case_id']} label={r['label']} base={r['base']:.2f} -> p={r['p']:.2f} "
                      f"chars={r['prompt_chars']:,}", flush=True)

    rows = [done[c] for c in ids if c in done]
    y = np.array([r["label"] == pos for r in rows])
    base = np.array([r["base"] for r in rows]); cal = np.array([r["p"] for r in rows])
    patient_of = dict(zip(cases["case_id"], cases["patient_id"])); patients = [patient_of[r["case_id"]] for r in rows]
    both = bool(y.any() and (~y).any())
    bacc = lambda s: round(float(balanced_accuracy_score(y, s >= 0.5)), 4) if both else None
    res = {"method": f"system2-guided-{a.mode}", "name": cfg.name, "model": model,
           "run": str(d.run), "system1_model": system1_model, "serialization": a.mode, "positive": pos, "notes": a.notes,
           "head": hmeta, "n": len(rows), "label_dist": {x: int(sum(1 for r in rows if r["label"] == x)) for x in d.decisions},
           "ranking": {"system1": _rk(y, base), "guided": {**_rk(y, cal), **(boot_delta(y, cal, base, patients) if both else {})}},
           "bacc_at_0.5": {"system1": bacc(base), "guided": bacc(cal),
                           "graph_decision": round(float(balanced_accuracy_score([r["label"] for r in rows], [r["graph_decision"] for r in rows])), 4)},
           "parse_failures": int(sum(1 for r in rows if not r["parsed"])),
           "usage_this_session": llm.cost_summary()["total"], "usage_recorded": usage_total(rows),
           "limit": a.limit, "seed": a.seed,
           "prompt_template_sha": hashlib.sha256((_SYSTEM + skill + notes).encode()).hexdigest()[:12], "time": time.strftime("%Y-%m-%d %H:%M")}
    (out_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("name", "n", "label_dist", "ranking", "bacc_at_0.5", "parse_failures")}, indent=1))


if __name__ == "__main__":
    main()
