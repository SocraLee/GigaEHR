"""LLM calls for System 2: token counts per case, and retries."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from harness.utils import llm

_USAGE = threading.local()

_ZERO = {"calls": 0, "in": 0, "cached_in": 0, "out": 0, "reasoning": 0}


def usage_begin():
    """Reset the token counter of this thread."""
    _USAGE.acc = dict(_ZERO)

def usage_take() -> dict:
    return dict(getattr(_USAGE, "acc", None) or _ZERO)

def _usage_dict(u) -> dict:
    """Token counts of one call, from Responses or chat-completions field names; `out` includes `reasoning`."""
    g = lambda o, *names: next((int(getattr(o, n)) for n in names if o is not None and getattr(o, n, None) is not None), 0)
    idet = getattr(u, "input_tokens_details", None) or getattr(u, "prompt_tokens_details", None)
    odet = getattr(u, "output_tokens_details", None) or getattr(u, "completion_tokens_details", None)
    return {"in": g(u, "input_tokens", "prompt_tokens"), "cached_in": g(idet, "cached_tokens"),
            "out": g(u, "output_tokens", "completion_tokens"), "reasoning": g(odet, "reasoning_tokens")}

def usage_total(rows: list) -> dict:
    """Summed usage of the response rows; rows without usage are only counted."""
    tot = {**_ZERO, "rows_with_usage": 0, "rows_without_usage": 0}
    for r in rows:
        u = r.get("usage")
        if not u:
            tot["rows_without_usage"] += 1
            continue
        tot["rows_with_usage"] += 1
        for k in _ZERO:
            tot[k] += int(u.get(k, 0))
    return tot

def read_responses(path: Path, model: str) -> dict:
    """{case_id: row} of a responses.jsonl, empty if there is none; stops if a row was written by another model."""
    rows = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line); rows[r["case_id"]] = r
            if r["model"] != model:
                raise SystemExit(f"{path} has answers of {r['model']}, not {model}; use another --out")
    return rows

def _chat_once(system: str, prompt: str, label: str, model: str, retries: int = 4) -> str:
    """One Responses-API call with up to `retries` attempts; tokens go to the thread counter and to llm._record.
    Models on another API go through llm.chat and are not counted per case."""
    if llm._spec(model)["api"] != "responses":
        return llm.chat(None, system, prompt, model=model, label=label)
    client = llm.make_client(model)
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            r = client.responses.create(model=model, input=[
                {"role": "system", "content": [{"type": "input_text", "text": system}]},
                {"role": "user", "content": [{"type": "input_text", "text": prompt}]}])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (2 ** attempt))
            continue
        u = getattr(r, "usage", None)
        llm._record(label, time.perf_counter() - t0, u)
        acc = getattr(_USAGE, "acc", None)
        if acc is not None and u is not None:
            acc["calls"] += 1
            for k, v in _usage_dict(u).items():
                acc[k] += v
        return getattr(r, "output_text", None) or ""
    raise RuntimeError("unreachable")

def chat_robust(system: str, prompt: str, label: str, model: str, outer: int = 6) -> str:
    """_chat_once with up to `outer` attempts, waiting 30, 60, 120, ... s in between."""
    for k in range(outer):
        try:
            return _chat_once(system, prompt, label, model)
        except Exception as e:
            if k == outer - 1:
                raise
            wait = 30 * (2 ** k)
            print(f"  [chat_robust] {type(e).__name__}: sleeping {wait}s then retrying ({k + 1}/{outer - 1})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")
