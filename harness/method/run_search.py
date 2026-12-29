"""The runnable methods: `pi0` (initial graph only) and `gigaehr` (full search)."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.method.compiler import compile_pi0, design_initialization  # noqa: E402
from harness.engine.runtime import Evaluator, edge_purity_metrics                 # noqa: E402
from harness.engine.confidence import graph_performance_report                    # noqa: E402
from harness.engine.ir import DecisionGraph                    # noqa: E402
from harness.utils.llm import resolve_model                   # noqa: E402
from harness.method.gate import Gate                           # noqa: E402
from harness.method.orchestrator import Orchestrator           # noqa: E402
from harness.method.program_delivery import copy_beam_files, deliver  # noqa: E402
from harness.utils.run_spec import RunSpec                    # noqa: E402
from harness.utils.types import Result                        # noqa: E402

from harness.dataset.data_engine import Dataset                      # noqa: E402


def _cls_metrics(graph, cases, decisions) -> dict:
    ev = Evaluator()
    res = ev.evaluate(graph, cases)
    y = [c.label for c in cases]
    p = [r.predicted or "__none__" for r in res]
    return {"bacc": round(ev.score(res), 4),
            "macro_f1": round(f1_score(y, p, labels=decisions, average="macro", zero_division=0), 4)}


def _compiled_pi0(cfg, ds: Dataset, *, guideline_text: str | None = None,
                  feature_schema: list[str] | None = None) -> DecisionGraph:
    # without a guideline the initial graph is one leaf with the train majority label
    if not cfg.guideline_path and not guideline_text:
        from harness.engine.ir import Node
        majority = Counter(c.label for c in ds.cases["train"]).most_common(1)[0][0]
        return DecisionGraph(entry="d0", nodes={"d0": Node("d0", "decision", decision=majority)})
    guideline_file = ROOT / cfg.guideline_path if cfg.guideline_path else None
    if guideline_text is None and (guideline_file is None or not guideline_file.is_file()):
        raise FileNotFoundError(f"configured guideline does not exist: {guideline_file}")
    model = resolve_model(cfg.model)
    text = guideline_text if guideline_text is not None else guideline_file.read_text()
    program_schema = (feature_schema if feature_schema is not None else
                 (ds.program_features if getattr(ds, "program_features", None) is not None else ds.features))
    return compile_pi0(text, cfg.cohort.decisions, program_schema,
                       model=model, probe=ds.cases["train"][:20])


def _git(args):
    import subprocess
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _code_version() -> dict:
    return {"git_tag": _git(["describe", "--tags", "--always"]) or "nogit",
            "git_commit": _git(["rev-parse", "--short", "HEAD"]) or "nogit",
            "git_dirty": bool(_git(["status", "--porcelain"]))}


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", str(s)).strip("-") or "x"


# experiments/runs/{git tag}+{model}/{task}/{YYYYMMDD-HHMMSS-pPID}/{method}/
# `latest` in the task directory links to the newest run; one timestamp per task and process.
_RUN_TS: dict = {}


def _run_base(cfg) -> Path:
    tag = _slug(_git(["describe", "--tags", "--always"]) or "nogit")
    backbone = _slug(resolve_model(cfg.model))
    return ROOT / "experiments" / "runs" / f"{tag}+{backbone}" / _slug(cfg.name)


def _rundir(cfg, method, reuse: bool = False) -> Path:
    import datetime
    import os
    base = _run_base(cfg)
    key = str(base)
    link = base / "latest"
    if reuse and key not in _RUN_TS and link.is_symlink():   # resume: directory of the last run
        _RUN_TS[key] = os.readlink(link)
    ts = _RUN_TS.get(key)
    if ts is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-p{os.getpid()}"
        ts, n = stamp, 2
        while (base / ts).exists():
            ts, n = f"{stamp}-{n}", n + 1
        _RUN_TS[key] = ts
    d = base / ts / method
    d.mkdir(parents=True, exist_ok=True)
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(ts)
    except Exception:
        pass
    return d


def run_pi0(ds: Dataset, cfg, resume: bool = False) -> Result:
    from harness.method import recall
    from harness.method.guideline_reader import read_guideline_for_task

    rd = _rundir(cfg, "pi0", reuse=resume)
    brief, full_text = (None, "")
    if cfg.guideline_path:
        try:
            brief, full_text = read_guideline_for_task(cfg)
        except Exception as exc:
            full_text = (ROOT / cfg.guideline_path).read_text()
            (rd / "guideline_brief_error.txt").write_text(str(exc))
    context = brief.compiler_text() if brief else (full_text or None)
    candidates = list(ds.history_streams)
    if getattr(cfg.search, "topology_guidance", False):
        design = design_initialization(
            context, cfg.cohort.decisions, candidates,
            task_context=cfg.cohort.label_def or cfg.cohort.disease, max_features=12,
            model=resolve_model(cfg.model), probe=[])
        promoted = design["promoted_features"]
        candidate_features = design["candidate_features"]
        g = design["initial_graph"]
    else:
        promoted = recall.select_core_features(cfg, candidates, context, max_features=12)
        candidate_features = [x for x in candidates if x not in set(promoted)]
        g = None
    pi0_ds = ds.materialize_view(promoted)
    schema = list(pi0_ds.program_features or pi0_ds.features)
    if g is None:
        g = _compiled_pi0(cfg, pi0_ds, guideline_text=context, feature_schema=schema)
    path = rd / "pi0.json"
    path.write_text(json.dumps(g.to_dict(), indent=2))
    (rd / "guideline_brief.json").write_text(json.dumps(brief.to_dict() if brief else None, indent=2))
    (rd / "promoted_features.json").write_text(json.dumps(promoted, indent=2))
    (rd / "candidate_features.json").write_text(json.dumps(candidate_features, indent=2))
    (rd / "topology_idea.json").write_text(json.dumps(g.topology_idea, indent=2))
    m = {"val_bacc": _cls_metrics(g, pi0_ds.cases["val"], ds.decisions)["bacc"],
         "sealed_bacc": _cls_metrics(g, pi0_ds.cases["sealed"], ds.decisions)["bacc"],
         "sealed_macro_f1": _cls_metrics(g, pi0_ds.cases["sealed"], ds.decisions)["macro_f1"]}
    return Result("pi0", m, artifacts={"pi0.json": path})


def run_search(ds: Dataset, cfg, resume: bool = False) -> Result:
    from harness.engine.ir import Node
    from harness.utils import llm as _llm
    import time as _time
    _llm.reset_cost()
    _t0 = _time.perf_counter()
    maj = Counter(c.label for c in ds.cases["train"]).most_common(1)[0][0]
    g_scratch = DecisionGraph(entry="d0", nodes={"d0": Node("d0", "decision", decision=maj)})
    rd = _rundir(cfg, "gigaehr", reuse=resume)
    base_schema = list(ds.program_features if getattr(ds, "program_features", None) is not None else ds.features)
    multimodal_cfg = getattr(cfg, "multimodal", None)
    multimodal_enabled = bool(multimodal_cfg and multimodal_cfg.active)
    (rd / "run_meta.json").write_text(json.dumps(
        {"task": cfg.name, "backbone": resolve_model(cfg.model),
         "run_dir": str(rd.relative_to(ROOT / "experiments" / "runs")),
         "config_hash": cfg.config_hash(), "cohort_hash": ds.cohort_hash,
         "split_hash": ds.split_hash, "variant": cfg.search.variant,
         "beam": getattr(cfg.search, "beam", 1), "patience": cfg.search.patience,
         "topology_guidance": bool(getattr(cfg.search, "topology_guidance", False)),
         "multimodal": asdict(multimodal_cfg) if multimodal_cfg is not None else {"enabled": False},
         "data_capabilities": cfg.cohort.data_capabilities,
         "features": {"base": base_schema,
                      "promotion": "beam-local; see beam*/promoted_features.json",
                      "history_streams": list(ds.history_streams),
                      "recall_n": ds.manifest.get("recall_n")},
         **_code_version()}, indent=2))
    def _mkspec(schema, topology_guidance=False, purify_edges=None):
        s = RunSpec.from_dict(dict(
            name=cfg.name, decision_task=cfg.cohort.label_def,
            decisions=cfg.cohort.decisions,
            feature_schema=list(schema),
            history_streams=ds.history_streams,
            data_capabilities=cfg.cohort.data_capabilities,
            model=resolve_model(cfg.model),
            max_steps=cfg.search.max_steps, patience=cfg.search.patience,
            feature_budget=cfg.search.feature_budget,
            craft_cap=getattr(cfg.search, "craft_cap", 0),
            prune_unused_features=getattr(cfg.search, "prune_unused_features", False),
            allow_abstain=cfg.search.allow_abstain,
            purify_edges=(cfg.search.purify_edges if purify_edges is None else purify_edges),
            purify_at=cfg.search.purify_at,
            purify_max=cfg.search.purify_max, purify_method=cfg.search.purify_method,
            val_metric=cfg.search.val_metric,
            topology_guidance=topology_guidance))
        s.validate()
        return s
    # the search runs `beam` times on the same splits
    beam = max(1, getattr(cfg.search, "beam", 1) or 1)
    # with 2 or more beams the last one starts from the majority-label leaf, without the guideline
    scratch_beam = (beam - 1) if (beam >= 2 and cfg.search.variant != "from-scratch") else -1
    from harness.engine import tracking
    from harness.method import recall as _recall
    from harness.method.guideline_reader import GuidelineBrief, read_guideline_for_task
    live = tracking.live_start(cfg, ds)
    _universe = getattr(ds, "universe", None)
    if _universe is None:
        raise RuntimeError("recall requires Dataset.universe from the data engine")
    best = None                                       # (val, graph, dataset, beam id)
    beams = {}                                        # finished beams, see program_delivery.deliver
    for bi in range(beam):
        rd_i = rd if beam == 1 else (rd / f"beam{bi}")
        rd_i.mkdir(parents=True, exist_ok=True)
        multimodal = None
        if resume:
            (rd_i / "CRASH.txt").unlink(missing_ok=True)
        try:
            is_scratch = cfg.search.variant == "from-scratch" or bi == scratch_beam
            # with 2 or more beams the last one gets no topology guidance and no purification
            beam_guided = bool(getattr(cfg.search, "topology_guidance", False)
                               and (beam == 1 or bi != beam - 1))
            beam_purify = bool(cfg.search.purify_edges and (beam == 1 or bi != beam - 1))
            brief_path = rd_i / "guideline_brief.json"
            promotion_path = rd_i / "promoted_features.json"
            candidate_path = rd_i / "candidate_features.json"
            pi0_path = rd_i / "pi0.json"
            brief = None
            if resume and promotion_path.is_file() and pi0_path.is_file():
                promoted = json.loads(promotion_path.read_text())
                if brief_path.is_file():
                    saved = json.loads(brief_path.read_text())
                    if saved:
                        brief = GuidelineBrief.from_dict(saved)
                beam_ds = ds.materialize_view(promoted)
                gb = DecisionGraph.from_dict(json.loads(pi0_path.read_text()))
                candidate_features = (json.loads(candidate_path.read_text()) if candidate_path.is_file()
                                      else [x for x in ds.history_streams if x not in set(promoted)])
            else:
                full_guideline = ""
                if not is_scratch and cfg.guideline_path:
                    try:
                        brief, full_guideline = read_guideline_for_task(cfg)
                    except Exception as exc:
                        # fall back to the full guideline text; the error is written to a file
                        guideline_file = ROOT / cfg.guideline_path
                        full_guideline = guideline_file.read_text()
                        (rd_i / "guideline_brief_error.txt").write_text(str(exc))
                guideline_context = brief.compiler_text() if brief else (
                    full_guideline if (full_guideline and not is_scratch) else None
                )
                candidates = list(ds.history_streams)
                if beam_guided:
                    design = design_initialization(
                        guideline_context, cfg.cohort.decisions, candidates,
                        task_context=cfg.cohort.label_def or cfg.cohort.disease,
                        max_features=12, model=resolve_model(cfg.model), probe=[])
                    promoted = design["promoted_features"]
                    candidate_features = design["candidate_features"]
                    gb = design["initial_graph"]
                else:
                    promoted = _recall.select_core_features(
                        cfg, candidates, guideline_context, max_features=12
                    )
                    candidate_features = [x for x in candidates if x not in set(promoted)]
                    gb = None
                beam_ds = ds.materialize_view(promoted)
                schema = list(beam_ds.program_features or beam_ds.features)
                if gb is None:
                    gb = (g_scratch.copy() if is_scratch else
                          _compiled_pi0(cfg, beam_ds, guideline_text=guideline_context,
                                        feature_schema=schema))
                brief_path.write_text(json.dumps(brief.to_dict() if brief else None, indent=2))
                promotion_path.write_text(json.dumps(promoted, indent=2))
                candidate_path.write_text(json.dumps(candidate_features, indent=2))
                pi0_path.write_text(json.dumps(gb.to_dict(), indent=2))
            schema = list(beam_ds.program_features or beam_ds.features)
            sb = _mkspec(schema, beam_guided, purify_edges=beam_purify)
            init_payload = {"beam": bi, "from_scratch": is_scratch,
                            "topology_guidance": beam_guided,
                            "topology_idea": gb.topology_idea,
                            "promoted_features": promoted,
                            "candidate_features": candidate_features,
                            "guideline_brief": brief.to_dict() if brief else None,
                            "initial_graph": gb.to_dict()}
            init_id = hashlib.sha256(json.dumps(init_payload, sort_keys=True).encode()).hexdigest()[:16]
            (rd_i / "initialization_meta.json").write_text(json.dumps(
                {**init_payload, "initialization_id": init_id, "scalar_schema": schema}, indent=2))
            gate_splits = beam_ds.as_gate_splits()
            if multimodal_enabled:
                from harness.method.multimodal.manager import build_multimodal_manager
                multimodal = build_multimodal_manager(
                    cfg, gate_splits, rd_i, resolve_model(cfg.model)
                )
            orch = Orchestrator(sb, gate_splits, gb.copy(), ledger_path=str(rd_i / "ledger.jsonl"),
                                checkpoint_path=str(rd_i / "checkpoint.json"), resume=resume,
                                on_val=(lambda step, val, graph, edits, proposals, _b=bi:
                                        live.on_val(_b, step, val, graph, edits, proposals)),
                                cfg=cfg, universe=_universe,
                                feature_budget=cfg.search.feature_budget, multimodal=multimodal)
            pi_i, mt_i = orch.run(verbose=False)
            (rd_i / "pi_final.json").write_text(json.dumps(pi_i.to_dict(), indent=2))
            (rd_i / "features.json").write_text(json.dumps(mt_i.get("ship_specs", []), indent=2))
            qpath = rd_i / "ship_queue.json"
            if qpath.is_file():
                qdata = json.loads(qpath.read_text())
                for entry in qdata.get("entries", []) + ([qdata["pi1"]] if qdata.get("pi1") else []):
                    entry["beam_id"] = bi
                    entry["promoted_features"] = promoted
                    entry["initialization_id"] = init_id
                qpath.write_text(json.dumps(qdata))
            # beams are compared on the gate metric
            v = orch.gate.score(pi_i, beam_ds.cases["val"])
            beams[bi] = {"run_dir": rd_i, "multimodal": multimodal, "pi0": gb, "ledger": orch.ledger}
            if best is None or v > best[0]:
                best = (v, pi_i, beam_ds, bi)
        except Exception:                             # a crashed beam is skipped
            import traceback
            if multimodal is not None:
                multimodal.close()
            (rd_i / "CRASH.txt").write_text(traceback.format_exc())
            print(f"[beam {bi}] CRASHED — skipped; traceback in {rd_i}/CRASH.txt")
    if best is None:
        raise RuntimeError(f"all {beam} beams crashed for {cfg.name}; see beam*/CRASH.txt")
    # time and tokens per expert
    costs = _llm.cost_summary()
    costs["wall_clock_s"] = round(_time.perf_counter() - _t0, 1)
    (rd / "costs.json").write_text(json.dumps(costs, indent=2))
    _tot = costs["total"]
    print(f"[cost] wall {costs['wall_clock_s']}s · {_tot['calls']} calls · "
          f"{_tot['in']//1000}k in / {_tot['out']//1000}k out tok · by expert: "
          + " ".join(f"{k}={v['calls']}c/{int(v['time'])}s/{(v['in']+v['out'])//1000}k"
                     for k, v in sorted(costs["per_expert"].items(), key=lambda x: -x[1]["time"])))
    delivered = None
    try:
        delivered = deliver(ds, rd, beams, pi1_floor=getattr(cfg.search, "pi1_floor", False))
    except Exception as exc:
        if multimodal_enabled:
            raise
        print(f"[delivery] skipped, the graph of the best beam is kept: {exc}")
    finally:
        for finished in beams.values():
            if finished["multimodal"] is not None:
                finished["multimodal"].close()
    if delivered is not None:
        pi, final_ds, winner_beam = delivered.graph, delivered.dataset, delivered.beam_id
    else:
        _, pi, final_ds, winner_beam = best
        copy_beam_files(beams[winner_beam]["run_dir"], rd)

    # every metric below belongs to the delivered graph and its beam
    pi0 = beams[winner_beam]["pi0"]
    accepted = [r for r in beams[winner_beam]["ledger"].rows() if r.get("action") == "accept"]
    series = [(r["step"], r["val_after"]) for r in accepted if r.get("val_after") is not None]
    ev = Evaluator()
    cbacc = lambda graph, cs: round(ev.score(ev.evaluate(graph, cs)), 4)
    val = final_ds.cases["val"]
    m = {"pi0_val_bacc": cbacc(pi0, val), "val_bacc": cbacc(pi, val), "gate_val_bacc": cbacc(pi, val),
         "n_edits": len(accepted), "winner_beam": winner_beam}
    gate = Gate(val, train=final_ds.cases["train"], metric=cfg.search.val_metric,
                decisions=cfg.cohort.decisions)
    if gate.metric == "auroc":
        m["pi0_val_auroc"] = round(gate.edge_auroc(pi0), 4)
        m["val_auroc"] = m["gate_val_auroc"] = round(gate.edge_auroc(pi), 4)
    if delivered is not None:
        m["delivery_strategy"] = delivered.strategy
        m["delivery_materialization_id"] = delivered.materialization_id
    m["pi0_sealed_bacc"] = cbacc(pi0, final_ds.cases["sealed"])
    m["sealed_bacc"] = cbacc(pi, final_ds.cases["sealed"])
    # terminal-edge purity fitted on train + val; the final report below replaces AUROC and AUPRC
    m.update(edge_purity_metrics(pi, list(final_ds.cases["train"]) + list(final_ds.cases["val"]),
                                 final_ds.cases["sealed"], ds.decisions))

    # balanced accuracy uses the graph decisions; AUROC / AUPRC use terminal-edge purity or the
    # edge-conditioned L1 head, both fitted on train, whichever ranks better on validation
    try:
        m.update(graph_performance_report(
            pi,
            final_ds.cases["train"],
            final_ds.cases["val"],
            final_ds.cases["sealed"],
            ds.decisions,
        ))
    except Exception as exc:
        print(f"[metrics] could not finalize graph performance report: {exc}")

    result = Result("gigaehr", m,
                    artifacts={"pi_final.json": rd / "pi_final.json", "ledger.jsonl": rd / "ledger.jsonl"},
                    series=series)
    live.finish(result)
    return result


REGISTRY = {
    "pi0": lambda ds, cfg, resume=False: run_pi0(ds, cfg, resume),
    "gigaehr": lambda ds, cfg, resume=False: run_search(ds, cfg, resume),
}
