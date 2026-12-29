#!/usr/bin/env python3
"""Serve the local experiment dashboard on loopback only."""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "monitor_dashboard.html"
STATE = ROOT / "local_monitor" / "state.json"
RUNS = ROOT / "runs"
PROPOSAL_ACTIONS = {"accept", "reject", "reject-invalid"}
PROPOSAL_FIELDS = (
    "step", "action", "edit", "hypothesis", "explanation",
    "val_before", "val_after", "wins", "losses", "accepted",
)
TASK_DISPLAY_BY_DISEASE: dict[str, str] = {}      # disease key -> display name


def _enrich_run_identity(run: dict) -> None:
    """Fill task_key, task_display and input_setting in place."""
    disease = str(run.get("disease") or "")
    config_name = str(run.get("task") or "")
    run["task_key"] = str(run.get("task_key") or disease or config_name or "unknown")
    run["task_display"] = TASK_DISPLAY_BY_DISEASE.get(
        disease, str(run.get("task_label") or config_name or disease or "unknown")
    )
    run["input_setting"] = str(run.get("input_setting") or "Structured")


def _run_artifact_dir(run: dict) -> Path | None:
    """Latest artifact directory of the run, or None."""
    try:
        pid = str(run["run_id"]).split("-", 2)[1]
        task = re.sub(r"[^A-Za-z0-9._+-]+", "-", str(run["task"])).strip("-") or "x"    # as in run_search
        dirs = [path.parent for path in RUNS.glob(f"*/{task}/*-p{pid}/gigaehr/run_meta.json")]
        return max(dirs, key=lambda path: path.stat().st_mtime_ns) if dirs else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _legacy_proposal_tail(run: dict) -> list[dict]:
    """Last three proposals in the run's ledger.jsonl."""
    try:
        root = _run_artifact_dir(run)
        if root is None:
            return []
        ledgers = list(root.glob("**/ledger.jsonl"))
        if not ledgers:
            return []
        ledger = max(ledgers, key=lambda path: path.stat().st_mtime_ns)
        rows = []
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row.get("action") in PROPOSAL_ACTIONS:
                rows.append({key: row.get(key) for key in PROPOSAL_FIELDS})
        return rows[-3:]
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return []


def _proposed_features(run: dict) -> list[dict]:
    """FeatureSpecs in the run's latest checkpoint.json, marked active or archived."""
    try:
        root = _run_artifact_dir(run)
        if root is None:
            return []
        checkpoints = list(root.glob("**/checkpoint.json"))
        if not checkpoints:
            return []
        data = json.loads(max(checkpoints, key=lambda p: p.stat().st_mtime_ns).read_text())
        archive = data.get("spec_archive") or {}
        active = set(data.get("active_spec_names") or [])
        out = []
        for name, raw in archive.items():
            kind = raw.get("kind", "")
            if kind == "expr":
                definition = raw.get("expr", "")
            elif kind == "agg":
                window = f", {raw.get('window_h')}h" if raw.get("window_h") else ""
                definition = f"{raw.get('op', '')}({raw.get('stream', '')}{window})"
            else:
                definition = raw.get("question", "")
            out.append({
                "name": name, "kind": kind, "definition": definition,
                "hypothesis": raw.get("hypothesis", ""),
                "source": raw.get("source", ""),
                "status": "active" if name in active else "archived",
            })
        return out
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return []


def _multimodal_queries(run: dict) -> list[dict]:
    try:
        root = _run_artifact_dir(run)
        if root is None:
            return []
        ledgers = list(root.glob("**/multimodal/requests.json"))
        ledgers.extend(root.glob("**/multimodal/*/requests.json"))
        ledgers = list(dict.fromkeys(ledgers))
        if not ledgers:
            return []
        keep = ("feature_name", "question", "schema", "categories", "aggregation",
                "request_step", "activation_step", "status", "model_name", "mode",
                "perception_scope")
        output = []
        for ledger in sorted(ledgers):
            data = json.loads(ledger.read_text())
            provider_id = data.get("provider_id") or ledger.parent.name
            for raw in data.get("requests", []):
                output.append({"provider_id": provider_id,
                               **{key: raw.get(key) for key in keep}})
        return output
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return []


def _state_payload() -> bytes:
    if not STATE.exists():
        return b'{"updated_at": null, "runs": {}}'
    try:
        state = json.loads(STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return b'{"updated_at": null, "runs": {}}'
    for run in state.get("runs", {}).values():
        _enrich_run_identity(run)
        for name, method in run.get("methods", {}).items():
            if name == "gigaehr":
                if not method.get("recent_proposals"):
                    method["recent_proposals"] = _legacy_proposal_tail(run)
                method["proposed_features"] = _proposed_features(run)
                method["multimodal_queries"] = _multimodal_queries(run)
    return json.dumps(state, default=str).encode()


class Handler(BaseHTTPRequestHandler):
    def _respond(self, *, send_body: bool) -> None:
        request_path = urlsplit(self.path).path
        if request_path in ("/", "/index.html"):
            path, ctype = DASHBOARD, "text/html; charset=utf-8"
        elif request_path == "/state.json":
            path, ctype = STATE, "application/json; charset=utf-8"
        else:
            self.send_error(404)
            return
        if path == STATE:
            payload = _state_payload()
        elif not path.exists():
            payload = b'{"updated_at": null, "runs": {}}' if path == STATE else b"dashboard missing"
        else:
            payload = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if send_body:
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        self._respond(send_body=True)

    def do_HEAD(self):
        self._respond(send_body=False)

    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("refusing non-loopback host; dashboard is local-only")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Local monitor: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
