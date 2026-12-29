"""One patient's feature rows as text for the LLM."""
from __future__ import annotations

import polars as pl

MAX_CHARS = {"compact": 160_000, "recent15": 480_000}      # ~40k / ~120k tokens

STREAM_LADDER = [15, 10, 5, 3, 1]


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v) < 1e6 else f"{v:.3g}"

def _when(offset_d: float) -> str:
    """`offset_d` = days before t0; negative = after t0."""
    if offset_d < 0:
        h = -offset_d * 24
        return f"{h:.0f}h after t0" if h < 48 else f"{-offset_d:.0f}d after t0"
    if offset_d < 2:
        return f"{offset_d * 24:.0f}h before t0"
    return f"{offset_d:.0f}d before t0" if offset_d < 365 else f"{offset_d / 365.25:.1f}y before t0"

def serialize(g: pl.DataFrame, mode: str, n_recent: int = 15) -> str:
    """`g`: rows (feature_name, offset_d, value, kind) of one case; the text is grouped by name prefix.

    Rows with a negative offset fall after t0, inside the task's forward observation window, and are included."""
    lines: dict[str, list[str]] = {}
    for fn, sub in g.sort(["feature_name", "offset_d"], descending=[False, True]).group_by("feature_name", maintain_order=True):
        fn = fn[0] if isinstance(fn, tuple) else fn
        ns = fn.split(":", 1)[0] if ":" in fn else "other"
        vals = sub["value"].to_list(); offs = sub["offset_d"].to_list()
        if mode == "compact":
            if len(vals) == 1:
                line = f"{fn} = {_fmt(vals[-1])} ({_when(offs[-1])})"
            else:
                line = (f"{fn}: latest={_fmt(vals[-1])} ({_when(offs[-1])}); n={len(vals)}, "
                        f"range {_fmt(min(vals))} to {_fmt(max(vals))}")
        else:
            pts = list(zip(offs, vals))[-n_recent:]                  # the n most recent, oldest first
            line = f"{fn}: " + ", ".join(f"{_fmt(v)} ({_when(o)})" for o, v in pts)
            if len(vals) > n_recent:
                line += f"  (+{len(vals) - n_recent} earlier values omitted)"
        lines.setdefault(ns, []).append(line)
    out = []
    for ns in sorted(lines):
        out.append(f"## {ns} ({len(lines[ns])} features)")
        out.extend(lines[ns])
    return "\n".join(out)
