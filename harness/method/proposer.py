"""Proposal (a hypothesis with its edits), the edit vocabulary shown to the LLM, and the parser of JSON edits."""
from __future__ import annotations

import json
from dataclasses import dataclass

from harness.engine.edits import (AddBin, CollapseNode, DeferForInfo, DeleteNode, Edit, EditBin, InsertOverride,
                    InsertRouter, InsertScoreCard, InsertTest, MergeNodes, Redirect, RemoveBin,
                    ReorderConjunction, SetCutoff, SetMissingRoute, SetThreshold)
from harness.engine.ir import TENTATIVE_GATE


@dataclass
class Proposal:
    """One hypothesis and its edits, applied in order and gated as one unit."""
    edits: list              # list[Edit]
    hypothesis: str          # why the cases fail
    explanation: str         # why the edits fix it
    source: str
    target: str = "group"    # 'group' (a pattern of cases) | 'single' (one case)

    def signature(self) -> str:
        return " ; ".join(e.signature() for e in self.edits)

    def describe(self) -> str:
        return " ; ".join(e.describe() for e in self.edits)

    def apply(self, graph):
        for e in self.edits:
            graph = e.apply(graph)
            if graph is None:                # precondition of a refactor not met
                raise ValueError(f"edit {e.describe()} not applicable (precondition failed)")
        return graph


def _path_str(graph, cr):
    """Execution path of one case: node[attr=value] per step, then the decision."""
    parts = []
    for nid in cr.path:
        n = graph.nodes.get(nid)
        if n is None:
            parts.append(nid)
        elif n.kind == "decision":
            parts.append(f"→{n.decision}")
        elif n.kind in ("score", "scorecard"):
            name = f"/{n.concept['name']}" if n.concept else ""
            parts.append(f"{nid}{name}({n.kind})")
        else:
            name = f"/{n.concept['name']}" if n.concept else ""
            parts.append(f"{nid}{name}[{n.attr}={cr.features.get(n.attr)}]")
    return " ".join(parts)


def _seq_str(cr, streams, maxpts=6):
    """The last `maxpts` points of each history stream of one case, as value@-hours before t0."""
    hist = getattr(cr, "history", {}) or {}
    lines = []
    for s in streams:
        pts = hist.get(s)
        if not pts:
            continue
        shown = pts[-maxpts:]                         # time-ascending
        seq = ", ".join(f"{round(v, 3)}@-{hb:g}h" for hb, v in shown)
        note = "  ⚠ only 1 point — no trend computable" if len(pts) == 1 else ""
        lines.append(f"        {s}(n={len(pts)}): [{seq}]{note}")
    return "\n".join(lines)


_VOCAB = """Edit vocabulary (choose the right tool per hypothesis):
- InsertOverride: a rule at the entry (default) or spliced onto an edge via on_node/on_branch —
    a case matching ALL conditions → a decision, else
    fall through. ONE condition = a simple override; TWO+ = a conjunction (e.g. high level AND renal
    impairment → DOWN). For a RANGE, use op "between" with value [lo,hi] — ONE node, not a le+ge chain.
    ops: truthy | lt | le | gt | ge | eq | between (value [lo,hi]).
    ATTR-vs-ATTR: to compare against ANOTHER attribute instead of a constant (e.g. current level
    exceeds the patient's OWN baseline: troponin gt baseline_troponin), set value to {"attr":"<feature>"}
    with a scalar op (lt|le|gt|ge|eq). If the RHS attribute is missing, the case routes as missing.
    {"type":"InsertOverride","conds":[{"attr":"...","op":"...","value":<num | [lo,hi] | {"attr":"<feature>"} | null>}, ...],"decision":"...","on_node":<id|null>,"on_branch":<int|"missing"|null>}
- InsertTest: splice a test onto an existing edge (interior). on_branch is a branch index or "missing".
    op supports "between" (value [lo,hi]) for a range; value {"attr":"<feature>"} for an attr-vs-attr compare.
    {"type":"InsertTest","on_node":"<id>","on_branch":<int|"missing">,"attr":"...","op":"...","value":<num|[lo,hi]|{"attr":"<feature>"}|null>,"decision":"..."}
- InsertRouter: a MULTI-WAY split on ONE attribute — ONE n-way node instead of a lopsided le+ge cascade.
    Ideal for an ordinal action ladder (e.g. a drug level → UP / SAME / DOWN / STOP). NUMERIC: ascending
    cuts [c1<c2<…] carve k+1 bands (band i = [c_{i-1}, c_i)); targets has len(cuts)+1 entries, one per band
    (low→high). CATEGORICAL: cuts are exact values, targets has one per value PLUS a final default.
    Each target is a decision label or an existing node id (a subgraph); omit on_node to place at the entry,
    or give on_node/on_branch to splice onto an edge.
    {"type":"InsertRouter","attr":"...","mode":"numeric|categorical","cuts":[c1,c2,...],"targets":["<dec|id>", ...(len cuts+1)],"on_node":<id|null>,"on_branch":<int|"missing"|null>}
- SetThreshold: change a branch's comparison value on a test node.
    {"type":"SetThreshold","node_id":"<id>","branch_index":<int>,"value":<num>}
- Redirect: point a branch to another node id or decision label.
    {"type":"Redirect","node_id":"<id>","branch_index":<int>,"to":"<node_id or decision>"}
- SetMissingRoute: change where a node routes when its attribute is missing.
    {"type":"SetMissingRoute","node_id":"<id>","to":"<node_id or decision>"}
- DeleteNode: remove a node; repoint its inbound edges to redirect_to.
    {"type":"DeleteNode","node_id":"<id>","redirect_to":"<node_id or decision>"}"""

_EDIT_TYPES = {"InsertOverride", "InsertCompoundOverride", "InsertTest", "InsertRouter", "SetThreshold",
               "Redirect", "SetMissingRoute", "DeleteNode",
               "CollapseNode", "MergeNodes", "ReorderConjunction", "DeferForInfo",
               "InsertScoreCard", "AddBin", "RemoveBin", "EditBin", "SetCutoff"}

# shown only when TENTATIVE_GATE is among the decisions
_DEFER_VOCAB = """Tentative decisions (ENABLED this run): when a subgroup is genuinely low-confidence from
the available data, you may still COMMIT to a best-guess class but flag it 'lean' and name what would
confirm it — rather than a silent confident guess. A tentative decision routes to a 'lean <class>' node:
it is SCORED EXACTLY AS <class> (lean POS ≡ POS on train and sealed), so it is NOT a free pass — the
gate judges the lean like any decision. EVERY tentative edge MUST (a) commit to a real class via `lean`
and (b) state what information is missing via `needs`.
- DeferForInfo: on an edge, cases matching a condition go to a tentative 'lean <lean>' decision.
    {"type":"DeferForInfo","on_node":"<id>","on_branch":<int|"missing">,"attr":"...","op":"...","value":<num|null>,"lean":"<POS|NEG|...>","needs":"what specific info would confirm it (e.g. a repeat troponin at 6h)"}"""

# scorecard node: total = sum of bin points; total >= cutoff -> decision, else fall through;
# a missing feature scores 0
_SCORECARD_VOCAB = """Scorecard edits (a clinical points rubric as ONE node — build it up bin by bin):
- InsertScoreCard: create the card for ONE decision, at the entry (default) or spliced onto an
    edge via on_node/on_branch. Splicing scores ONLY the cases that reach that edge, which is
    how you purify a subgroup whose residual signal is spread across many weak features. A bin scores a feature by which
    bucket its value falls in: splits ascending, points has len(splits)+1 (2 buckets = single threshold).
    A card MUST have **≥3 bins** (a clinical checklist has ≥3 items; a 1–2 item card is just a
    threshold rule — use InsertOverride for that). Build a real multi-factor rubric.
    DIRECTION (monotonicity prior, STRONGLY recommended): set "direction" to +1 if a HIGHER feature value
    should give MORE points (points must be non-decreasing across buckets), -1 if higher → FEWER points
    (non-increasing), 0/omit if genuinely non-monotone (e.g. sodium, where both extremes are abnormal).
    Declare it from CLINICAL knowledge of the dose-response — it forbids overfit point reversals.
    {"type":"InsertScoreCard","decision":"...","cutoff":<num>,"on_node":<id|null>,"on_branch":<int|"missing"|null>,"bins":[
        {"feature":"...","splits":[t1,t2,...],"points":[p0,p1,...],"direction":<+1|-1|0>,"rationale":"clinical reason"}, ...(≥3)]}
- AddBin: add ONE scoring criterion to an existing card node (set direction per the rule above).
    {"type":"AddBin","node_id":"<card id>","feature":"...","splits":[t1,...],"points":[p0,p1,...],"direction":<+1|-1|0>,"rationale":"..."}
- EditBin: change a bin's cut boundaries, per-bucket points, and/or direction (omit a field to leave it).
    {"type":"EditBin","node_id":"<card id>","bin_index":<int>,"splits":[...]|null,"points":[...]|null,"direction":<+1|-1|0>|null}
- RemoveBin: drop a redundant/nonsensical criterion.  {"type":"RemoveBin","node_id":"<card id>","bin_index":<int>}
- SetCutoff: change the decision threshold.            {"type":"SetCutoff","node_id":"<card id>","value":<num>}
Points are SMALL INTEGERS (clinical style, higher = more toward the decision). Missing feature = 0 points."""


_FEATURE_TMPL = (
    "\n\nCREATE FEATURES (long-horizon MEMORY for sequence→prediction): the graph is "
    "ORDER-BLIND; it reads only scalar features. To exploit TREND / TIMING / HISTORY, create a "
    "durable feature that distills the event sequence into a scalar. Add a top-level \"features\":[…], each:\n"
    '  expr: {"name":"...","kind":"expr","expr":"<arithmetic over existing feature names>",'
    '"hypothesis":"clinical reason","explanation":"..."}\n'
    '  agg:  {"name":"...","kind":"agg","op":"exists|count|count_distinct|sum|mean|min|max|last|delta|slope|time_since",'
    '"stream":"<stream>","window_h":<hours>,"hypothesis":"...","explanation":"..."}\n'
    "  op semantics — EXISTENCE/COUNT ops treat an ABSENT source as 0 (the event did not happen; "
    "use for context/presence features): exists (1 if any event else 0), count (# events), "
    "count_distinct (# distinct values). VALUE ops need data and are NULL when the source is absent "
    "(the graph then routes via missing_to): last, mean, min, max, sum, delta, slope, time_since.\n"
    "SOURCES you can aggregate ('stream' field) — two kinds:\n"
    "  (i) numeric measurement time-series (e.g. potassium, creatinine) — for trend/value ops;\n"
    "  (ii) patient-CONTEXT attributes named '<category>: <full name>' — a colon and a space. The "
    "category words depend on the database (e.g. 'diagnosis: end stage renal disease', "
    "'medication: digoxin', 'condition: Systemic lupus erythematosus', 'drug: hydroxychloroquine "
    "Oral Product [rollup]'). Take the categories from the sources listed below; do not assume.\n"
    "HOW TO READ A CONTEXT ATTRIBUTE — two cases:\n"
    "  • If its name appears in 'π reads these attributes' above, it is ALREADY a materialized 0/1 "
    "scalar (1 = present, 0 = absent): branch on it DIRECTLY (compound cond "
    "{\"attr\":\"diagnosis: end stage renal disease\",\"op\":\"ge\",\"value\":1}).\n"
    "  • Otherwise it is an event STREAM: distill it with an agg feature {\"kind\":\"agg\","
    "\"op\":\"exists\",\"stream\":\"diagnosis: end stage renal disease\",\"window_h\":0} first.\n"
    "Either way use the EXACT name; never invent suffixes like '_exists_720h'.\n"
    "INSIDE AN expr, SPELL EVERY NAME AS ITS SLUG. 'expr' is arithmetic over identifiers, so a "
    "name carrying a colon, a space or a bracket cannot appear literally. The SLUG of a name: "
    "lowercase it, and replace every run of non-alphanumeric characters with a single '_'.\n"
    "    'diagnosis: end stage renal disease'  ->  diagnosis_end_stage_renal_disease\n"
    "    'medication: Vancomycin [count]'      ->  medication_vancomycin_count\n"
    "    'lab: Cholesterol.total/Cholesterol in HDL [Mass Ratio]'  ->  "
    "lab_cholesterol_total_cholesterol_in_hdl_mass_ratio\n"
    "So a burden score over several attributes is {\"kind\":\"expr\",\"expr\":"
    "\"diagnosis_end_stage_renal_disease + medication_digoxin\"}.\n"
    "NEVER PUT A NAME IN QUOTES INSIDE AN expr. \"diagnosis: x\" + 1 parses as a STRING, not a "
    "reference — the feature is then silently null forever and nothing reports an error. Write the "
    "bare slug: diagnosis_x + 1.\n"
    "If two available features share a slug the reference resolves to NOTHING (the feature is null "
    "and the graph routes via missing_to) — when that risk exists, distill each attribute into an "
    "agg feature you name yourself and combine THOSE.\n"
    "Available sources: {streams}.\nExisting features (base + promoted + created): {created}.\n"
    "You may create {budget_left} more feature(s). You MUST also give an edit that USES the "
    "created new feature (threshold/compound/score)."
)


_CONCEPT_VOCAB = """
OPTIONAL concept annotation on a node-CREATING edit: add
  "concept":{"name":"<short stable clinical subproblem>","intent":"<one sentence describing why this node routes cases>"}
ONLY for a major topology anchor. Most nodes should have NO concept. Never annotate leaves, narrow exception
rules, each rung of a conjunction, or every node merely for completeness. Concepts do not affect prediction."""
_VOCAB += "\n" + _CONCEPT_VOCAB

# edits that keep the decisions and change the topology
_REFACTOR_VOCAB = """Mid-level structural refactors (restructure existing logic WITHOUT a rebuild — they
preserve the decision, only make it cleaner/more robust; use when the fix is topology, not a new rule):
- CollapseNode: remove a REDUNDANT test whose branches all lead to the same place (it decides nothing);
    inbound edges repoint to that target. Applied down a chain, collapses a convoluted path to one edge.
    {"type":"CollapseNode","node_id":"<id>"}
- MergeNodes: two IDENTICAL nodes (same attr/branches/routes) are the same test written twice — share one.
    {"type":"MergeNodes","keep_id":"<id>","drop_id":"<id>"}
- ReorderConjunction: reorder an AND-chain so the cheaper / higher-coverage / less-often-missing test is
    checked FIRST (same decision, more robust). order is a permutation of the chain positions [0..k-1].
    {"type":"ReorderConjunction","head_id":"<chain head id>","order":[<perm of 0..k-1>]}"""


def _on_branch(e):
    """Branch index, "missing", or None when the edit names no branch."""
    ob = e.get("on_branch")
    return ob if ob == "missing" else (int(ob) if ob is not None else None)


def _build_edit(e: dict, decisions: set[str]) -> Edit | None:
    """Edit from one JSON object; None if it is malformed or not allowed."""
    try:
        t = e["type"]
        if t not in _EDIT_TYPES:
            return None
        if t in ("InsertOverride", "InsertCompoundOverride", "InsertTest") and e.get("decision") not in decisions:
            return None
        if t in ("InsertOverride", "InsertCompoundOverride"):
            if "conds" in e:
                conds = [(c["attr"], c["op"], c.get("value")) for c in e.get("conds", []) if c.get("attr")]
            else:                                              # one condition given at the top level
                conds = [(e["attr"], e["op"], e.get("value"))] if e.get("attr") else []
            if not conds:
                return None
            return InsertOverride(conds, e["decision"], e.get("concept"),
                                  e.get("on_node"), _on_branch(e))
        if t == "InsertTest":
            ob = e["on_branch"]
            ob = ob if ob == "missing" else int(ob)
            return InsertTest(e["on_node"], ob, e["attr"], e["op"], e.get("value"), e["decision"],
                              e.get("concept"))
        if t == "InsertRouter":
            tgts = [str(x) for x in e.get("targets", [])]
            cuts = e.get("cuts", [])
            if len(tgts) != len(cuts) + 1 or not cuts:
                return None
            mode = e.get("mode", "numeric")
            if mode == "numeric":
                cuts = [float(c) for c in cuts]
            ob = e.get("on_branch")
            ob = ob if ob in (None, "missing") else int(ob)
            return InsertRouter(e["attr"], cuts, tgts, mode, e.get("on_node"), ob, e.get("missing_to"),
                                e.get("concept"))
        if t == "SetThreshold":
            return SetThreshold(e["node_id"], int(e["branch_index"]), e["value"])
        if t == "Redirect":
            return Redirect(e["node_id"], int(e["branch_index"]), str(e["to"]))
        if t == "SetMissingRoute":
            return SetMissingRoute(e["node_id"], str(e["to"]))
        if t == "DeleteNode":
            return DeleteNode(e["node_id"], str(e["redirect_to"]))
        if t == "CollapseNode":
            return CollapseNode(str(e["node_id"]))
        if t == "MergeNodes":
            return MergeNodes(str(e["keep_id"]), str(e["drop_id"]))
        if t == "ReorderConjunction":
            return ReorderConjunction(str(e["head_id"]), [int(i) for i in e["order"]])
        if t == "DeferForInfo":
            lean = str(e.get("lean", ""))
            if (TENTATIVE_GATE not in decisions or lean not in decisions
                    or not str(e.get("needs", "")).strip()):
                return None
            ob = e["on_branch"]
            ob = ob if ob == "missing" else int(ob)
            return DeferForInfo(e["on_node"], ob, e["attr"], e["op"], e.get("value"), lean,
                                str(e["needs"]), e.get("concept"))
        if t == "InsertScoreCard":
            if e.get("decision") not in decisions:
                return None
            bins = [{"feature": str(b["feature"]), "splits": [float(s) for s in b.get("splits", [])],
                     "points": [float(p) for p in b["points"]], "rationale": b.get("rationale", ""),
                     "direction": int(b.get("direction", 0) or 0)}
                    for b in e.get("bins", []) if b.get("feature") and b.get("points")]
            if len(bins) < 3:
                return None
            return InsertScoreCard(bins, float(e["cutoff"]), e["decision"], e.get("concept"),
                                   e.get("on_node"), _on_branch(e))
        if t == "AddBin":
            return AddBin(e["node_id"], str(e["feature"]), [float(s) for s in e.get("splits", [])],
                          [float(p) for p in e["points"]], e.get("rationale", ""),
                          int(e.get("direction", 0) or 0))
        if t == "RemoveBin":
            return RemoveBin(e["node_id"], int(e["bin_index"]))
        if t == "EditBin":
            return EditBin(e["node_id"], int(e["bin_index"]),
                           None if e.get("splits") is None else [float(s) for s in e["splits"]],
                           None if e.get("points") is None else [float(p) for p in e["points"]],
                           None if e.get("direction") is None else int(e["direction"]))
        if t == "SetCutoff":
            return SetCutoff(e["node_id"], float(e["value"]))
    except Exception:
        return None
    return None


def _extract_json(text: str) -> dict:
    """The first JSON object in the text; {} if there is none or it does not parse."""
    try:
        if "```" in text:
            text = text.split("```")[1].removeprefix("json").strip()
        start = text.find("{")
        if start < 0:
            return {}
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return json.loads(text[start:i + 1])
    except Exception:
        return {}
    return {}
