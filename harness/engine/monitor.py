"""Local run records: a JSONL ledger of search steps and a file-locked state.json with run progress."""
from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

_REQUIRED = (
    "step", "action", "hypothesis", "explanation", "edit",
    "val_before", "val_after", "wins", "losses", "accepted",
)


class Ledger:
    def __init__(self, path: str | Path, resume: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not (resume and self.path.exists()):
            self.path.write_text("")     # resume=True keeps earlier rows

    def append(self, entry: dict) -> None:
        missing = [k for k in _REQUIRED if k not in entry]
        if missing:
            raise ValueError(f"ledger row missing required fields: {missing}")
        entry = {**entry, "wall_clock": round(time.time(), 3)}
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def rows(self) -> list[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]


ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "experiments" / "local_monitor"
STATE = STORE / "state.json"
LOCK = STORE / ".lock"
_ACTIVE = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_state() -> dict:
    if not STATE.exists():
        return {"updated_at": _now(), "runs": {}}
    try:
        return json.loads(STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return {"updated_at": _now(), "runs": {}}


def _mutate(fn) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_state()
        fn(state)
        state["updated_at"] = _now()
        tmp = STORE / f".state.{os.getpid()}.{time.time_ns()}.tmp"
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
        os.replace(tmp, STATE)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _scalars(metrics: dict) -> dict:
    return {str(k): v for k, v in metrics.items()
            if isinstance(v, (str, int, float, bool)) and not str(k).startswith("_")}


def _edit_tail(rows) -> list[dict]:
    """Last 3 accepted edits, selected fields."""
    keep = ("step", "action", "edit", "hypothesis", "explanation",
            "val_before", "val_after", "wins", "losses")
    return [{k: row.get(k) for k in keep} for row in (rows or [])][-3:]


def _proposal_tail(rows) -> list[dict]:
    """Last 3 proposals, accepted or rejected, selected fields."""
    keep = ("step", "action", "edit", "hypothesis", "explanation",
            "val_before", "val_after", "wins", "losses", "accepted")
    return [{k: row.get(k) for k in keep} for row in (rows or [])][-3:]


class RunMonitor:
    def __init__(self, cfg, ds, methods: list[str], task_label: str = "", run_label: str = ""):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}-{os.getpid()}-{cfg.config_hash()[:8]}"
        self.task = task_label.strip() or cfg.name
        self.task_key = str(cfg.cohort.disease or cfg.name)
        slides = getattr(getattr(cfg, "multimodal", None), "active", [])
        self.input_setting = "Structured + vision" if slides else "Structured"
        self.run_label = run_label.strip() or self.run_id
        self.comparable_key = f"{ds.cohort_hash}:{ds.split_hash}"
        self.primary_metric = getattr(getattr(cfg, "search", None), "val_metric", "auroc")

        def add(state):
            state.setdefault("runs", {})[self.run_id] = {
                "run_id": self.run_id,
                "task": cfg.name,
                "task_label": self.task,
                "task_key": self.task_key,
                "input_setting": self.input_setting,
                "run_label": self.run_label,
                "disease": cfg.cohort.disease,
                "config_hash": cfg.config_hash(),
                "cohort_hash": ds.cohort_hash,
                "split_hash": ds.split_hash,
                "comparable_key": self.comparable_key,
                "primary_metric": self.primary_metric,
                "model": getattr(cfg, "model", "") or "default",
                "methods_requested": list(methods),
                "status": "running",
                "started_at": _now(),
                "finished_at": None,
                "n": dict(ds.manifest.get("n", {})),
                "methods": {},
                "progress": [],
                "error": None,
            }
        _mutate(add)

    def method_start(self, method: str) -> None:
        def update(state):
            state["runs"][self.run_id]["methods"][method] = {
                "status": "running", "started_at": _now(), "finished_at": None,
                "metrics": {}, "error": None, "graph": None,
                "recent_accepted_edits": [],
                "recent_proposals": [],
                "proposed_features": [],
                "multimodal_queries": [],
            }
        _mutate(update)

    def progress(self, method: str, beam: int, step: int, val: float,
                 graph: dict | None = None, accepted_edits=None,
                 proposals=None) -> None:
        def update(state):
            run = state["runs"][self.run_id]
            run["progress"].append({
                "at": _now(), "method": method, "beam": int(beam),
                "step": int(step), "val": round(float(val), 6),
                "metric": self.primary_metric,
            })
            run["progress"] = run["progress"][-5000:]
            item = run["methods"].setdefault(method, {})
            if graph is not None:
                item["graph"] = graph
            item["recent_accepted_edits"] = _edit_tail(accepted_edits)
            item["recent_proposals"] = _proposal_tail(proposals)
        _mutate(update)

    def method_finish(self, method: str, metrics: dict, artifacts: dict | None = None) -> None:
        graph = None
        path = (artifacts or {}).get("pi_final.json")
        if path:
            try:
                graph = json.loads(Path(path).read_text())
            except (OSError, json.JSONDecodeError, TypeError):
                pass

        def update(state):
            item = state["runs"][self.run_id]["methods"].setdefault(method, {})
            item.update(status="complete", finished_at=_now(), metrics=_scalars(metrics), error=None)
            if graph is not None:
                item["graph"] = graph
        _mutate(update)

    def method_fail(self, method: str, exc: BaseException) -> None:
        def update(state):
            item = state["runs"][self.run_id]["methods"].setdefault(method, {})
            item.update(status="failed", finished_at=_now(), metrics={},
                        error=f"{type(exc).__name__}: {exc}")
        _mutate(update)

    def finish(self, error: BaseException | None = None) -> None:
        def update(state):
            run = state["runs"][self.run_id]
            run["status"] = "failed" if error else "complete"
            run["finished_at"] = _now()
            run["error"] = f"{type(error).__name__}: {error}" if error else None
        _mutate(update)


def start(cfg, ds, methods: list[str], task_label: str = "", run_label: str = "") -> RunMonitor:
    global _ACTIVE
    _ACTIVE = RunMonitor(cfg, ds, methods, task_label=task_label, run_label=run_label)
    return _ACTIVE


def active() -> RunMonitor | None:
    return _ACTIVE
