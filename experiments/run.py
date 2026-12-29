"""Run one experiment: build the dataset once, then run each method of the config on it.

    python experiments/run.py experiments/configs/rhabdo_dx_v31_auroc.yaml
    python experiments/run.py experiments/configs/rhabdo_dx_v31_auroc.yaml --resume

Progress is written to the local monitor (experiments/monitor.py); --wandb also logs to Weights & Biases.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.utils.llm import resolve_model               # noqa: E402
from harness.utils.config import load_config           # noqa: E402
from harness.dataset.data_engine import build_dataset        # noqa: E402
from harness.method.run_search import REGISTRY as _METHODS   # noqa: E402
from harness.method.recall import recall_pool                # noqa: E402
REGISTRY = dict(_METHODS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--wandb", action="store_true",
                    help="also log to Weights & Biases")
    ap.add_argument("--no-wandb", action="store_true",
                    help="no W&B logging (default)")
    ap.add_argument("--task-label", default="",
                    help="human-readable task name shown in the local monitor")
    ap.add_argument("--run-label", default="",
                    help="human-readable run name shown in the local monitor")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the last checkpoint")
    ap.add_argument("--variant", default=None, choices=["standard", "no-rules", "from-scratch"])
    ap.add_argument("--only", default=None, help="run only this method (e.g. gigaehr)")
    ap.add_argument("--methods", default=None,
                    help="comma-separated methods (gigaehr, pi0); default: the methods of the config")
    ap.add_argument("--abstain", action="store_true",
                    help="allow tentative 'lean <class>' leaves, scored as that class")
    ap.add_argument("--max-steps", type=int, default=None, help="override search.max_steps for this run")
    ap.add_argument("--patience", type=int, default=None, help="override search.patience for this run")
    ap.add_argument("--uniform", action="store_true",
                    help="set split.kind to uniform; a built dataset keeps its stored split")
    ap.add_argument("--beam", type=int, default=None,
                    help="number of independent runs; the final graph is chosen on validation")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.variant:
        cfg.search.variant = args.variant
    if args.abstain:
        cfg.search.allow_abstain = True
    if args.max_steps is not None:
        cfg.search.max_steps = args.max_steps
    if args.patience is not None:
        cfg.search.patience = args.patience
    if args.beam is not None:
        cfg.search.beam = args.beam
    if args.uniform:
        cfg.split.kind = "uniform"
    if args.only and args.methods:
        ap.error("--only and --methods are mutually exclusive")
    if args.only or args.methods:
        requested = [name.strip() for name in (args.only or args.methods).split(",") if name.strip()]
        unknown = [name for name in requested if name not in REGISTRY]
        if unknown:
            ap.error(f"unknown methods: {', '.join(unknown)}")
        cfg.methods = requested
    ds = build_dataset(cfg, recall_pool_fn=recall_pool)
    from harness.engine import monitor as local_monitor
    monitor = local_monitor.start(
        cfg, ds, cfg.methods, task_label=args.task_label, run_label=args.run_label
    )
    comparable = f"{ds.cohort_hash}:{ds.split_hash}"
    print(f"experiment: {cfg.name}  (config {cfg.config_hash()})")
    print(f"model: {resolve_model(cfg.model)}   comparable_key = {comparable}")
    print(f"n: train {ds.manifest['n']['train']}  val {ds.manifest['n']['val']}  sealed {ds.manifest['n']['sealed']}")
    print(f"label dist (train): {ds.manifest['label_dist']['train']}")
    print(f"local monitor: run_id={monitor.run_id}  dashboard: python experiments/monitor.py")
    print("-" * 60)

    use_wandb = args.wandb and not args.no_wandb
    if use_wandb:
        import os
        os.environ.setdefault("WANDB_INIT_TIMEOUT", "180")   # seconds
        from harness.engine import tracking
        tracking.LIVE = True                 # log validation metrics during the search

    results = []
    try:
        for name in cfg.methods:
            monitor.method_start(name)
            try:
                res = REGISTRY[name](ds, cfg, resume=args.resume)
            except BaseException as exc:
                monitor.method_fail(name, exc)
                raise
            scalar = {k: v for k, v in res.metrics.items() if isinstance(v, (int, float, str))}
            print(f"[{name}] {json.dumps(scalar)}")
            results.append(res)
            monitor.method_finish(name, res.metrics, res.artifacts)
        monitor.finish()
    except BaseException as exc:
        monitor.finish(exc)
        raise
    print("-" * 60)
    print("done; logged to the local monitor" + (" and wandb project 'gigaehr'" if use_wandb else ""))


if __name__ == "__main__":
    main()
