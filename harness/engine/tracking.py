"""Optional wandb tracking.

Metric keys: {disease}/val_beam{k} over {disease}/step during the search, test/{task}/{metric} at the end.
The run config holds cohort_hash and split_hash; compare only runs where both match.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import wandb

PROJECT = "gigaehr"


def _slug(s: str) -> str:
    """Lower-case metric-key prefix, "experiment" if empty."""
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_") or "experiment"


def _group(cfg) -> str:
    return _slug(cfg.name)


def _log_test(cfg, metrics):
    """Log the final sealed and validation AUROC and balanced accuracy as test/{task}/{metric}."""
    pts = {f"test/{cfg.name}/{m}": metrics.get(m)
           for m in ("sealed_auroc", "val_auroc", "sealed_bacc", "val_bacc")
           if isinstance(metrics.get(m), (int, float))}
    if not pts:
        return
    try:
        wandb.log(pts)
        for k, v in pts.items():
            wandb.run.summary[k] = v
    except Exception:
        pass


def _version_tag() -> str:
    """Nearest git tag, or "v0"."""
    try:
        t = subprocess.check_output(["git", "describe", "--tags", "--abbrev=0"],
                                    cwd=str(Path(__file__).resolve().parents[2]),
                                    stderr=subprocess.DEVNULL).decode().strip()
        return t or "v0"
    except Exception:
        return "v0"


def _backend(cfg) -> str:
    """First part of the endpoint host name, or "na"."""
    from harness.utils.llm import resolve_model, _spec
    try:
        host = _spec(resolve_model(cfg.model))["endpoint"].split("//", 1)[-1].split("/", 1)[0]
    except Exception:
        return "na"
    return host.split(".")[0]


def _run_name(cfg) -> str:
    """{task}-{git tag}-{model}-{endpoint host}, plus -{GIGAEHR_RUN_SUFFIX} if that variable is set."""
    import os
    from harness.utils.llm import resolve_model
    backbone = resolve_model(cfg.model)
    suffix = os.environ.get("GIGAEHR_RUN_SUFFIX", "").strip()
    return f"{cfg.name}-{_version_tag()}-{backbone}-{_backend(cfg)}" + (f"-{suffix}" if suffix else "")


LIVE = False        # set by run.py; True also logs to wandb during the search


class _NoLive:
    def on_val(self, *a, **k): pass
    def finish(self, *a, **k): pass


class _LocalLive:
    """Writes validation scores to the local monitor."""
    def on_val(self, beam, step, val, graph=None, accepted_edits=None, proposals=None):
        try:
            from harness.engine.monitor import active
            monitor = active()
            if monitor is not None:
                monitor.progress("gigaehr", beam, step, val, graph, accepted_edits, proposals)
        except Exception:
            pass

    def finish(self, result=None):
        pass


class _CombinedLive:
    def __init__(self, *targets):
        self.targets = targets

    def on_val(self, *args):
        for target in self.targets:
            target.on_val(*args)

    def finish(self, result=None):
        for target in self.targets:
            target.finish(result)


def live_start(cfg, ds, project: str = PROJECT):
    """Step logger with on_val(beam, step, val, ...) and finish(result).

    It writes to the local monitor and, if LIVE is set and wandb starts, to a wandb run.
    """
    local = _LocalLive()
    if not LIVE:
        return local
    disease = _slug(cfg.cohort.disease)
    name = _run_name(cfg)
    # the same config and name resume the same wandb run
    run_id = hashlib.sha256(f"{cfg.config_hash()}:{name}".encode()).hexdigest()[:16]
    try:
        run = wandb.init(project=project, group=_group(cfg), job_type="gigaehr", name=name,
                         id=run_id, resume="allow", reinit=True,
                         config={"disease": cfg.cohort.disease, "experiment": cfg.name,
                                 "cohort_hash": ds.cohort_hash, "split_hash": ds.split_hash,
                                 "search": asdict(cfg.search)})
    except Exception as e:
        print(f"[warn] wandb live init failed ({type(e).__name__}); search continues, no live curve")
        return local
    step_key = f"{disease}/step"
    wandb.define_metric(step_key)

    class _Live:
        def __init__(self):
            self._seen = set()

        def on_val(self, beam, step, val, graph=None, accepted_edits=None, proposals=None):
            try:
                k = f"{disease}/val_beam{beam}"
                if k not in self._seen:
                    wandb.define_metric(k, step_metric=step_key)
                    self._seen.add(k)
                wandb.log({step_key: step, k: val})
            except Exception:
                pass

        def finish(self, result=None):
            if result is not None:
                for kk, vv in result.metrics.items():
                    if isinstance(vv, (int, float, str)):
                        wandb.run.summary[kk] = vv
                _log_test(cfg, result.metrics)
            run.finish()

    return _CombinedLive(local, _Live())
