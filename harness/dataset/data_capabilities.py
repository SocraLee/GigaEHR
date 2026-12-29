"""Prompt section describing which data a source database offers."""
from __future__ import annotations

import json
from collections import Counter


def _description(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def render_capability_profile(profile=None, available_names=()) -> str:
    """Prompt text from the configured profile (dict, list or None) and the 20 most common name prefixes."""
    lines = ["DATABASE CAPABILITY PROFILE (availability boundary, not a feature recommendation):"]
    if isinstance(profile, dict) and profile:
        for name, description in profile.items():
            lines.append(f"- {name}: {_description(description)}")
    elif isinstance(profile, list) and profile:
        lines.extend(f"- {_description(item)}" for item in profile)
    else:
        lines.append("- No database-specific profile was declared; use only exact attributes/streams shown below.")

    namespaces = Counter()
    for raw in available_names or ():
        name = str(raw).strip()
        if not name:
            continue
        namespace = name.split(":", 1)[0].strip() if ":" in name else name.split("_", 1)[0]
        namespaces[namespace or "unclassified"] += 1
    if namespaces:
        observed = ", ".join(f"{name} ({count})" for name, count in namespaces.most_common(20))
        lines.append(f"Observed candidate namespaces in the development data: {observed}.")
    lines.append("Do not invent unavailable modalities, tables, columns, or event streams.")
    return "\n".join(lines)
