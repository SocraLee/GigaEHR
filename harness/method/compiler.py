"""An LLM turns guideline text, or a candidate feature pool, into the initial graph."""
from __future__ import annotations

import json
from collections import Counter

from harness.engine.ir import Branch, DecisionGraph, Node
from harness.engine.runtime import Validator

_SYSTEM = (
    "You compile a clinical guideline into an executable decision graph (a DAG). "
    "The graph is deterministic and runs with no LLM at inference: each test node examines "
    "one attribute and routes on its value; a MISSING attribute follows a dedicated "
    "'missing_to' edge (never impute). Leaf 'decision' nodes emit a decision label. "
    "Use only attributes from the given list, but you need NOT use every available attribute — "
    "use ONLY the ones the GUIDELINE actually relies on, and prefer a MINIMAL graph that faithfully "
    "reflects the guideline's logic. Extra attributes exist for later learning."
)

_SCHEMA = """Reply ONLY with JSON of this exact shape:
{
  "entry": "<node_id>",
  "nodes": {
    "<node_id>": {"kind":"test","attr":"<attr>","missing_to":"<node_id>",
       "concept":{"name":"<optional short major subproblem>","intent":"<optional one sentence>"},
       "branches":[{"op":"gt","to":"<node_id>","value":0.0},{"op":"else","to":"<node_id>"}]},
    "<node_id>": {"kind":"decision","decision":"<one of the allowed decisions>"}
  }
}
Rules: every test node MUST have an 'else' branch and a 'missing_to'; every 'to'/'missing_to'
must reference an existing node id; ops are lt|le|gt|ge|eq|truthy|between|else;
'between' value is [lo,hi]; decision nodes use only the allowed decisions."""

_CONCEPT_RULES = (
    "Concept is OPTIONAL and never changes execution. Add it only to a few major routing nodes that "
    "represent a stable clinical subproblem. Most nodes should have no concept. Never annotate decision "
    "leaves, narrow exception rules, or every node for completeness. If present, concept needs both a "
    "short name and one-sentence intent."
)


def _prompt(guideline_text, decisions, feature_schema, err=None):
    p = (f"Allowed decisions: {list(decisions)}\n"
         f"Available attributes (use only those the guideline relies on): {list(feature_schema)}\n\n"
         f"Guideline:\n{guideline_text}\n\n{_SCHEMA}\n{_CONCEPT_RULES}")
    if err:
        p += f"\n\nYour previous attempt was invalid: {err}\nFix it and reply with corrected JSON."
    return p


def _extract_json(text: str) -> dict:
    if "```" in text:
        text = text.split("```")[1].removeprefix("json").strip()
    s = text.find("{")
    depth = 0
    for i in range(s, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return json.loads(text[s:i + 1])
    raise ValueError("no JSON object found")


def _ensure_total(graph: DecisionGraph, decisions: list[str], probe: list) -> DecisionGraph:
    """Add an `else` branch to test nodes without one.

    It leads to the most common label in `probe`, or to the first decision when `probe` is empty.
    """
    incomplete = [n for n in graph.nodes.values()
                  if n.kind == "test" and not any(b.op == "else" for b in n.branches)]
    if not incomplete:
        return graph
    labels = [getattr(c, "label", None) for c in probe]
    labels = [l for l in labels if l]
    default = Counter(labels).most_common(1)[0][0] if labels else (decisions[0] if decisions else "NONE")
    dnode = next((nid for nid, n in graph.nodes.items()
                  if n.kind == "decision" and n.decision == default), None)
    if dnode is None:
        dnode = f"_auto_{default}"
        graph.nodes[dnode] = Node(dnode, "decision", decision=default)
    for n in incomplete:
        n.branches.append(Branch("else", dnode))
    return graph


def compile_pi0(guideline_text: str, decisions: list[str], feature_schema: list[str],
                *, client=None, model: str | None = None,   # None = llm.DEFAULT_MODEL
                attempts: int = 3, probe: list | None = None) -> DecisionGraph:
    """Compile guideline text into a validated graph; raises RuntimeError after `attempts` failures."""
    from harness.utils.llm import chat, make_client
    client = client or make_client()
    validator = Validator(decisions=set(decisions))
    err = None
    for _ in range(attempts):
        raw = chat(client, _SYSTEM, _prompt(guideline_text, decisions, feature_schema, err), model)
        try:
            g = DecisionGraph.from_dict(_extract_json(raw))
            g = _ensure_total(g, decisions, probe or [])
        except Exception as e:
            err = f"parse error: {e}"
            continue
        unknown = g.feature_refs() - set(feature_schema)
        if unknown:
            err = f"attributes outside the list: {sorted(unknown)}"
            continue
        ok, msg = validator.validate(g, probe or [])
        if ok:
            return g
        err = msg
    raise RuntimeError(f"π₀ compilation failed after {attempts} attempts: {err}")


_DESIGN_SYSTEM = (
    "You jointly initialize a small, executable clinical decision graph and its feature set. "
    "First form one concise high-level topology idea, then select only the candidate features needed "
    "to instantiate a supported part of that design. Every executable routing node MUST read a selected "
    "real feature; never create constant/always-true/place-holder nodes. A planned distinction that lacks "
    "a usable feature stays in the topology paragraph rather than becoming a fake executable node."
)

_DESIGN_SCHEMA = """Reply ONLY with JSON:
{
  "topology_idea":"one concise paragraph describing the preferred high-level organization",
  "promoted_features":["exact candidate name", ...],
  "initial_graph": {
    "entry":"<node_id>",
    "nodes": {
      "<node_id>": {"kind":"test","attr":"<promoted feature>","missing_to":"<node_id>",
        "concept":{"name":"<optional short major subproblem>","intent":"<optional one sentence>"},
        "branches":[{"op":"truthy","to":"<node_id>","value":null},
                    {"op":"else","to":"<node_id>","value":null}]},
      "<node_id>": {"kind":"decision","decision":"<allowed decision>"}
    }
  }
}
Use at most {max_features} promoted features, copied EXACTLY from the candidate pool. The graph may be
partial or even a single decision leaf when the available features do not support the full plan. Every
test requires an else branch and missing_to. Ops: lt|le|gt|ge|eq|truthy|between|else. {_concept_rules}"""


def design_initialization(guideline_text: str | None, decisions: list[str], candidate_features: list[str],
                          *, task_context: str = "", max_features: int = 12, client=None,
                          model: str | None = None, attempts: int = 3,
                          probe: list | None = None) -> dict:
    """Topology, feature choice and initial graph from one LLM reply, with up to `attempts` tries.

    Returns {topology_idea, promoted_features, candidate_features (the rest of the pool), initial_graph}.
    `probe` cases are used for validation and for the default `else` label.
    """
    from harness.utils.llm import chat, make_client
    client = client or make_client()
    candidates = list(dict.fromkeys(str(x) for x in candidate_features))
    allowed = set(candidates)
    schema = (_DESIGN_SCHEMA.replace("{max_features}", str(max_features))
                            .replace("{_concept_rules}", _CONCEPT_RULES))
    context = f"\n\nOPTIONAL GUIDELINE EXCERPT:\n{guideline_text[:6000]}" if guideline_text else ""
    base = (f"Task/classes: {list(decisions)}\nTask context: {task_context or '(not provided)'}"
            f"{context}\n\nCANDIDATE FEATURE POOL:\n" + "\n".join(candidates) + f"\n\n{schema}")
    err = None
    validator = Validator(decisions=set(decisions))
    for _ in range(attempts):
        prompt = base + (f"\n\nPrevious attempt invalid: {err}\nReturn corrected JSON." if err else "")
        raw = chat(client, _DESIGN_SYSTEM, prompt, model, label="initialization")
        try:
            data = _extract_json(raw)
            promoted = list(dict.fromkeys(str(x) for x in data.get("promoted_features", [])))
            if len(promoted) > max_features or any(x not in allowed for x in promoted):
                raise ValueError("promoted_features must be exact pool names within the promotion budget")
            graph = DecisionGraph.from_dict(data["initial_graph"])
            graph.topology_idea = " ".join(str(data.get("topology_idea", "")).split())[:1200] or None
            if not graph.topology_idea:
                raise ValueError("topology_idea is required when topology guidance is enabled")
            emitted = {n.decision for n in graph.nodes.values() if n.kind == "decision"}
            if not emitted.issubset(set(decisions)):
                raise ValueError(f"initial graph emits decisions outside the closed task: {sorted(emitted-set(decisions))}")
            refs = graph.feature_refs()
            if not refs.issubset(set(promoted)):
                raise ValueError(f"initial graph reads unpromoted/placeholder features: {sorted(refs-set(promoted))}")
            graph = _ensure_total(graph, decisions, probe or [])
            reachable, todo = set(), [graph.entry]
            while todo:
                nid = todo.pop()
                if nid in reachable or nid not in graph.nodes:
                    continue
                reachable.add(nid)
                node = graph.nodes[nid]
                todo.extend(b.to for b in node.branches)
                if node.missing_to:
                    todo.append(node.missing_to)
            if reachable != set(graph.nodes):
                raise ValueError(f"initial graph contains unreachable nodes: {sorted(set(graph.nodes)-reachable)}")
            ok, msg = validator.validate(graph, probe or [])
            if not ok:
                raise ValueError(msg)
            return {"topology_idea": graph.topology_idea, "promoted_features": promoted,
                    "candidate_features": [x for x in candidates if x not in set(promoted)],
                    "initial_graph": graph}
        except Exception as exc:
            err = str(exc)
    raise RuntimeError(f"initialization design failed after {attempts} attempts: {err}")
