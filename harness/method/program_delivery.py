"""Delivery: picks one graph from the queues of all beams and writes it to the run directory."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from harness.dataset.data_engine import Dataset
from harness.engine.ir import DecisionGraph
from harness.engine.runtime import Evaluator
from harness.method.features import FeatureRegistry, FeatureSpec, missing_graph_features

SHIP_MARGIN = 0.01         # max distance from the best val score

_BEAM_FILES = ("ledger.jsonl", "pi_final.json", "features.json", "edit_history.json",
               "conversations.jsonl", "checkpoint.json", "guideline_brief.json",
               "promoted_features.json", "candidate_features.json", "pi0.json",
               "initialization_meta.json")


@dataclass
class Delivered:
    graph: DecisionGraph
    dataset: Dataset                  # every split, with the features the graph reads
    beam_id: int
    strategy: str                     # rule returned by select_delivery
    materialization_id: str | None    # folder under materializations/; None with slides


def pi1_band(pi1_pool):
    """First accepted graph of each beam, if within SHIP_MARGIN of the best of them."""
    ents = [e for e in pi1_pool if e]
    if not ents:
        return []
    best = max(e["val"] for e in ents)
    return [e for e in ents if e["val"] >= best - SHIP_MARGIN - 1e-12]


def _val_bacc_ranked(entries, ev, val_cases, val_case_factory):
    """The entry with the highest balanced accuracy on validation; None without validation cases."""
    if not entries or (val_cases is None and val_case_factory is None):
        return None
    best, best_score = None, -1.0
    for e in entries:
        try:
            graph = DecisionGraph.from_dict(e["pi"])
            cases = val_case_factory(e) if val_case_factory is not None else val_cases
            results = ev.evaluate(graph, cases)
            ok, tot = {}, {}
            for r, c in zip(results, cases):
                tot[c.label] = tot.get(c.label, 0) + 1
                ok[c.label] = ok.get(c.label, 0) + (1 if r.correct else 0)
            if not tot:
                continue
            score = sum(ok[k] / tot[k] for k in tot) / len(tot)
        except Exception:
            continue
        # ties: fewer nodes, then the earlier step
        if best is None or (score, -e["nodes"], -e["step"]) > (best_score, -best["nodes"], -best["step"]):
            best, best_score = e, score
    return best


def select_delivery(entries, ev, *, val_cases=None, val_case_factory=None, pi1_pool=None):
    """The graph to deliver, as (rule, entry); (None, None) when nothing can be scored on validation.

      valbacc_top1           highest validation balanced accuracy within the margin of the best val
      valbacc_top1_pi1floor  only with `pi1_pool`: when valbacc_top1 is the initial graph, the same ranking
                             over the first accepted graph of each beam

    Validation cases come from `val_cases`, or per entry from `val_case_factory(entry)`.
    """
    ents = list(entries.entries if hasattr(entries, "entries") else entries)
    if not ents:
        return None, None
    best = max(e["val"] for e in ents)
    near = [e for e in ents if e["val"] >= best - SHIP_MARGIN - 1e-12]
    pick = _val_bacc_ranked(near, ev, val_cases, val_case_factory)
    if pick is None:
        return None, None
    if pi1_pool and pick["step"] < 0:
        # step -1 is the initial graph
        floor = _val_bacc_ranked(pi1_band(pi1_pool), ev, val_cases, val_case_factory)
        if floor is not None:
            return "valbacc_top1_pi1floor", floor
    return "valbacc_top1", pick


def copy_beam_files(beam_dir: Path, run_dir: Path) -> None:
    """Copy the files of one beam to the run directory."""
    if beam_dir == run_dir:
        return
    for name in _BEAM_FILES:
        if (beam_dir / name).exists():
            shutil.copy(beam_dir / name, run_dir / name)


def _read_queues(run_dir: Path, beams: dict) -> tuple[list, list]:
    """(queued graphs, first accepted graphs) of the finished beams."""
    finished = {beam["run_dir"] for beam in beams.values()}
    paths = [p for p in run_dir.glob("beam*/ship_queue.json") if p.parent in finished]
    if not paths and (run_dir / "ship_queue.json").exists():
        paths = [run_dir / "ship_queue.json"]
    pool, pi1_pool = [], []
    for path in paths:
        queue = json.loads(path.read_text())
        pool += queue.get("entries", [])
        if queue.get("pi1"):
            pi1_pool.append(queue["pi1"])
    return pool, pi1_pool


def _specs(entry: dict) -> list[FeatureSpec]:
    out = []
    for name, raw in (entry.get("specs") or {}).items():
        value = dict(raw)
        value.setdefault("name", name)
        out.append(FeatureSpec(**{k: v for k, v in value.items() if k in FeatureSpec.__dataclass_fields__}))
    return out


def _entry_dataset(ds: Dataset, entry: dict) -> Dataset:
    """Copy of the dataset with the promoted and created features of one queue entry, on every split."""
    entry_ds = ds.materialize_view(entry["promoted_features"])
    specs = _specs(entry)
    missing = missing_graph_features(
        DecisionGraph.from_dict(entry["pi"]), {spec.name: spec for spec in specs},
        getattr(entry_ds, "program_features", None) or entry_ds.features)
    if missing:
        raise RuntimeError("candidate graph is missing FeatureSpecs for: " + ", ".join(sorted(missing)))
    entry_ds.attach_spec_streams(specs)
    registry = FeatureRegistry()
    for spec in specs:
        registry.add(spec)
    for split_cases in entry_ds.cases.values():
        registry.inject(split_cases)
    return entry_ds


def _write_materialization(root: Path, ds: Dataset, entry: dict, entry_ds: Dataset) -> str:
    """Write the feature values of the delivered graph; returns the folder name."""
    payload = {
        "cohort_hash": ds.cohort_hash,
        "split_hash": ds.split_hash,
        "beam_id": entry["beam_id"],
        "initialization_id": entry["initialization_id"],
        "promoted_features": entry["promoted_features"],
        "feature_specs": entry.get("specs") or {},
    }
    mid = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    target = root / mid
    if not (target / "values.parquet").is_file():
        target.mkdir(parents=True, exist_ok=True)
        rows = [{"case_id": case.id, "split": split, "feature_name": name, "value": value}
                for split, split_cases in entry_ds.cases.items()
                for case in split_cases for name, value in case.features.items()]
        pl.DataFrame(rows).write_parquet(target / "values.parquet")
        (target / "feature_specs.json").write_text(json.dumps(
            {"promoted": payload["promoted_features"],
             "dynamic": list(payload["feature_specs"].values())}, indent=2))
        (target / "manifest.json").write_text(json.dumps(
            {**payload, "materialization_id": mid,
             "n_rows": len(rows), "time_unit": "hours-before-t0"}, indent=2))
    return mid


def deliver(ds: Dataset, run_dir: Path, beams: dict, *, pi1_floor: bool = False) -> Delivered | None:
    """Select one graph over all finished beams and write it, with the files of its beam, to `run_dir`.

    `beams` is {beam id: {"run_dir": Path, "multimodal": MultimodalManager or None, ...}}.
    With slides, the sealed cases are answered for the questions of the selected graph only.
    None when the queues are empty.
    """
    pool, pi1_pool = _read_queues(run_dir, beams)
    if not pool:
        return None
    strategy, entry = select_delivery(
        pool, Evaluator(), val_case_factory=lambda e: _entry_dataset(ds, e).cases["val"],
        pi1_pool=pi1_pool if pi1_floor else None)
    if entry is None:
        raise RuntimeError("no graph in the queues could be scored on validation")
    graph, beam = DecisionGraph.from_dict(entry["pi"]), beams[entry["beam_id"]]
    if beam["multimodal"] is not None:
        beam["multimodal"].prepare_delivery(
            graph, {spec.name: spec for spec in _specs(entry)}, ds.cases["sealed"])
    entry_ds = _entry_dataset(ds, entry)
    mid = None if beam["multimodal"] is not None else _write_materialization(
        run_dir / "materializations", ds, entry, entry_ds)
    copy_beam_files(beam["run_dir"], run_dir)
    (run_dir / "pi_final.json").write_text(json.dumps(entry["pi"], indent=2))
    (run_dir / "features.json").write_text(json.dumps(list((entry.get("specs") or {}).values()), indent=2))
    (run_dir / "delivery_materialization.json").write_text(json.dumps({
        "beam_id": entry["beam_id"], "materialization_id": mid,
        "promoted_features": entry["promoted_features"], "delivery_strategy": strategy,
        "val": entry["val"], "nodes": entry["nodes"], "step": entry["step"]}, indent=2))
    print(f"[delivery] {strategy}: beam={entry['beam_id']} val={entry['val']} "
          f"nodes={entry['nodes']} step={entry['step']}")
    return Delivered(graph, entry_ds, entry["beam_id"], strategy, mid)
