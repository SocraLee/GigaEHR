"""LLM client for OpenAI-compatible endpoints.

Set `_ENDPOINT` and `DEFAULT_MODEL` below; the key is read from $GIGAEHR_LLM_KEY or ~/.gigaehr_llm_key.
"""
from __future__ import annotations

DEFAULT_MODEL = "gpt-5.6-sol"                    # deployment name

_ENDPOINT = "https://<your-endpoint>/v1"         # any OpenAI-compatible base URL
# "api": "responses", or anything else for chat completions; "env_key": variable with the API key
MODELS = {
    "gpt-5.6-sol":              {"endpoint": _ENDPOINT, "api": "responses", "auth": "key",
                                   "env_key": "GIGAEHR_LLM_KEY"},
}

_CLIENTS: dict = {}      # {endpoint: OpenAI client}
_KEY = None


def resolve_model(model: str | None) -> str:
    return model or DEFAULT_MODEL


def _spec(model: str) -> dict:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; add it to harness.utils.llm.MODELS (endpoint + api)")
    return MODELS[model]


def _key(spec: dict):
    """API key from the variable spec["env_key"]; ~/.gigaehr_llm_key is used when GIGAEHR_LLM_KEY is not set."""
    global _KEY
    cache_key = (spec["endpoint"], spec.get("env_key"))
    if not isinstance(_KEY, dict):
        _KEY = {}
    if cache_key not in _KEY:
        import os
        from pathlib import Path
        env_name = spec.get("env_key")
        value = os.environ.get(env_name, "") if env_name else ""
        if not value and env_name == "GIGAEHR_LLM_KEY":
            p = Path.home() / ".gigaehr_llm_key"
            if p.exists():
                value = p.read_text().strip()
        if not value:
            source = f"set ${env_name}" if env_name else "configure the provider key"
            raise RuntimeError(f"no API key for {spec['endpoint']}: {source}")
        _KEY[cache_key] = value
    return _KEY[cache_key]


def make_client(model: str | None = None):
    from openai import OpenAI
    import httpx
    spec = _spec(resolve_model(model))
    ep = spec["endpoint"]
    if ep not in _CLIENTS:
        api_key = _key(spec)
        # timeouts in seconds; retries are handled in chat()
        _CLIENTS[ep] = OpenAI(
            base_url=ep, api_key=api_key, max_retries=0,
            timeout=httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=30.0))
    return _CLIENTS[ep]


# time and token counts per label
import threading as _threading

_COST_LOCK = _threading.Lock()
_COST: dict = {}                       # {label: {"calls", "time" (s), "in", "out" (tokens)}}
_LABEL = _threading.local()            # current label of each thread


def set_label(label):
    """Set the cost label for the chat() calls of this thread."""
    _LABEL.v = label


def reset_cost():
    with _COST_LOCK:
        _COST.clear()


def _record(label, dt, usage):
    it = (getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None) or 0) if usage else 0
    ot = (getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None) or 0) if usage else 0
    with _COST_LOCK:
        d = _COST.setdefault(label or "?", {"calls": 0, "time": 0.0, "in": 0, "out": 0})
        d["calls"] += 1
        d["time"] += dt
        d["in"] += int(it)
        d["out"] += int(ot)


def cost_summary():
    """{'per_expert': {label: {calls, time, in, out}}, 'total': {...}}; time in seconds, in/out in tokens."""
    with _COST_LOCK:
        per = {k: {**v, "time": round(v["time"], 1)} for k, v in _COST.items()}
    tot = {"calls": sum(v["calls"] for v in per.values()),
           "time": round(sum(v["time"] for v in per.values()), 1),
           "in": sum(v["in"] for v in per.values()), "out": sum(v["out"] for v in per.values())}
    return {"per_expert": per, "total": tot}


def chat(client, system: str, user: str, model: str | None = None, retries: int = 4, label: str = "") -> str:
    """Response text for one system + user prompt; client=None uses the cached client of the model.

    Any error is retried with exponential backoff, up to `retries` attempts in total.
    Time and tokens are recorded under `label`, or the label set by set_label().
    """
    import time
    model = resolve_model(model)
    spec = _spec(model)
    client = client or make_client(model)
    lbl = label or getattr(_LABEL, "v", "?")
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            if spec["api"] == "responses":
                r = client.responses.create(model=model, input=[
                    {"role": "system", "content": [{"type": "input_text", "text": system}]},
                    {"role": "user", "content": [{"type": "input_text", "text": user}]}])
                _record(lbl, time.perf_counter() - t0, getattr(r, "usage", None))
                return getattr(r, "output_text", None) or ""
            r = client.chat.completions.create(model=model, messages=[
                {"role": "system", "content": system}, {"role": "user", "content": user}])
            _record(lbl, time.perf_counter() - t0, getattr(r, "usage", None))
            return r.choices[0].message.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (2 ** attempt))         # 2s, 4s, 8s
