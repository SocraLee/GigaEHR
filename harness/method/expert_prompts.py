"""System prompts of the experts and the text blocks of their user prompts."""
from __future__ import annotations

import json

from harness.engine.ir import TENTATIVE_GATE
from harness.method.expert_io import Ctx, _display_features
from harness.method.proposer import _FEATURE_TMPL, _path_str, _seq_str


def examples_block(graph, wrong, rng, streams, k=10):
    """Text of k misclassified cases, sampled in equal shares per label.

    A label with fewer cases than its share gives all it has; the rest comes from the other labels.
    """
    by: dict = {}
    for c in wrong:
        by.setdefault(c.label, []).append(c)
    labels = sorted(by)
    quota = {l: 0 for l in labels}
    remaining = min(k, len(wrong))
    while remaining > 0:
        progressed = False
        for l in labels:
            if remaining > 0 and quota[l] < len(by[l]):
                quota[l] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    sample = []
    for l in labels:
        sample.extend(rng.sample(by[l], quota[l]))
    rng.shuffle(sample)
    out = []
    for c in sample:
        seq = _seq_str(c, streams)
        out.append(f"  case(doctor={c.label}, π→{c.predicted}): {json.dumps(_display_features(c.features))}\n"
                   f"    PATH: {_path_str(graph, c)}" + (f"\n    seq:\n{seq}" if seq else ""))
    return "\n".join(out)


def _base(ctx: Ctx) -> str:
    shown = sorted(d for d in ctx.decisions if d != TENTATIVE_GATE)
    tnote = ""
    if TENTATIVE_GATE in ctx.decisions:
        tnote = ("\n(A decision node with \"tentative\": true is a 'lean <decision>': it commits to that "
                 "real class — scored exactly as it — but flagged low-confidence; its incoming edge's "
                 "note says what info would confirm it.)")
    graph_dict = ctx.graph.to_dict()
    graph_dict.pop("topology_idea", None)             # shown as text if topology_guidance is on
    topology = ((f"CURRENT TOPOLOGY IDEA (soft planning guidance; revise if inaccurate):\n"
                 f"{ctx.graph.topology_idea}\n\n")
                if ctx.topology_guidance and ctx.graph.topology_idea else "")
    return (getattr(ctx, "task_brief", "") + f"Decisions allowed: {shown}{tnote}\n\n" + topology
            + f"Current graph:\n{json.dumps(graph_dict, indent=2)}\n\n"
            f"TRAIN snapshot (per node: subset share of total; within it each label's share of its own "
            f"class + per-class acc):\n{ctx.snapshot_str}\n\n"
            f"Cases the graph gets WRONG (shared sample):\n{ctx.examples}\n")


def _attrs(ctx) -> list[str]:
    """Feature names for the prompt; names that are codes are followed by their concept: "name (= title)"."""
    titles = getattr(ctx, "titles", None) or {}
    return [f"{n} (= {titles[n]})" if n in titles else n for n in (ctx.feature_names or [])]


def _feature_note(streams, created, budget_left=None):
    """Instructions for creating features.

    created: all attributes the graph can read, not only created ones; budget_left: None = no cap.
    """
    note = _FEATURE_TMPL.replace("{streams}", str(streams or "(none)")) \
                        .replace("{created}", str(list(created or []) or "(none)"))
    if budget_left is None:
        return note.replace("You may create {budget_left} more feature(s).",
                            "You may create new features.")
    return note.replace("{budget_left}", str(max(0, int(budget_left))))


def _pool_block(pool, kinds) -> str:
    """Results of earlier requests of the given kinds, as text; "" if there are none."""
    if not pool:
        return ""
    items = []
    for k in kinds:
        for it in pool.get(k, []) or []:
            if k == "recall":
                items.append(f"  [recall] you asked for '{it['request']}' ({it['rationale'][:60]}). Nearest real "
                             f"columns: {'; '.join(it['candidates'])}")
            elif k == "cart":
                items.append(f"  [cart @ {it['node']}, n={it.get('n')}] ({it['rationale'][:60]}):\n    "
                             + it["result"].replace("\n", "\n    "))
            elif k == "score":
                items.append(f"  [score fit] ({it['rationale'][:60]}): {it['result']}")
            elif k == "diagnostic":
                items.append(f"  [diagnostic] ({it['rationale'][:60]}): {it['result']}")
    if not items:
        return ""
    return ("\nRESULTS OF YOUR EARLIER REQUESTS (resolved between rounds). NOTE: these were requested "
            "against an EARLIER graph — the node/region may have CHANGED since; reconcile with the "
            "CURRENT graph above before using them:\n" + "\n".join(items) + "\n")


def _reply(narrate: bool, feature: bool = False, requests_hint: str = "", fit_hint: bool = False) -> str:
    parts = ['Reply ONLY as JSON with these OPTIONAL keys (omit / empty when you have nothing):']
    if narrate:
        parts.append('"narration": a concise plain-language description of the graph FROM YOUR ANGLE '
                     '(what it currently does + what you notice),')
    parts.append('"proposals":[{"hypothesis":"clinical cause","explanation":"why your edit(s) help — your '
                 'reasoning lives here","edits":[ {..edit..}, ...(≤3 coordinated) ]}]')
    if fit_hint:
        parts.append('"fits":[{"features":["<feature>","<feature>",...],"decision":"...",'
                     '"concept":{"name":"optional major anchor","intent":"optional intent"}}]  — the engine FITS '
                     'a sparse L1-logistic SCORE over these features and inserts it THIS round as a '
                     'self-explaining rule (score = bias + Σ wᵢ·featureᵢ ≥0 → decision; the weights are '
                     'DATA-FIT, not guessed). Use it when SEVERAL features additively push toward ONE '
                     'decision and no single threshold captures them — one multi-signal linear rule in one node,')
    if feature:
        parts.append('"features":[{..FeatureSpec: name,kind(expr|agg),expr|op+stream+window_h,hypothesis..}]')
    if requests_hint:
        parts.append('"requests":[{"kind":"' + requests_hint + '","target":"...","rationale":"why you want it"'
                     ' (+ any extra keys the tool needs)}]  — resolved next round, use them then')
    return (" ".join(parts) + " GROUP-FIRST: prefer one hypothesis whose edits fix a whole pattern. "
            "Propose as MANY distinct well-grounded hypotheses as the wrong cases genuinely warrant "
            "(no fixed cap) — explore thoroughly. A bundle of coordinated edits under ONE hypothesis "
            "counts as one proposal; aim for ≤5 edits per bundle, and if you truly need more, justify why.")


_SYS_HEUR = (
    "You are a clinical reasoner. From the WRONG cases (and the high-yield candidate splits offered), "
    "state the HEURISTIC RULES doctors follow (severity thresholds, contraindications, trend logic, etc.) and "
    "propose edits. Use ONLY clinical knowledge + the data shown. Prefer rules that generalize across a "
    "group. Put your reasoning in each edit's `explanation`.")


_SYS_FEAT = (
    "You own the FEATURE lifecycle. The graph is order-blind (reads scalars only), so you (a) CRAFT durable "
    "features that distill a case's event history into a scalar, and (b) ACQUIRE clinically-decisive signals "
    "that are missing — request them by name and bind them next round. First NARRATE where features feed the "
    "graph's decisions, then craft/propose. Every edit carries a hypothesis + your reasoning.")


_SYS_MULTIMODAL_REQUEST = (
    "You are a senior clinician and multimodality decision-graph expert. Audit and explain the "
    "CURRENT clinical decision graph before requesting any additional evidence. Your narration must "
    "explicitly interpret the entry point, clinical priority order, major routes to each decision, and "
    "missing-data fallbacks; do not merely say that a feature is absent. Then identify medically "
    "important uncertainty or missing logic that the current structured "
    "features cannot resolve. You may inspect exactly the AVAILABLE MODALITY described in the request "
    "only by asking a limited number of closed-schema evidence questions. Treat that capability "
    "description as a hard boundary: never ask for molecular, temporal, clinical, or visual facts the "
    "stated modality cannot observe. Each question should target a specific graph "
    "weakness, have a medically justified relationship to the decision, and explain how its possible "
    "answers could contribute to the decision-making. Never ask for a paraphrase of a prior request. "
    "Prefer robust observable clinical concepts. Return JSON only."
)


_SYS_MULTIMODAL_INTEGRATE = (
    "You are a senior clinician and the multimodality FEATURE-INTEGRATION expert for an executable "
    "clinical decision graph. New modality-derived variables have just become available. Work like the "
    "feature expert: explicitly narrate the CURRENT graph's entry, clinical priority order, major "
    "decision routes, and missing-data fallbacks before explaining where these variables fit. Audit their medical "
    "meaning, missingness, support, and possible contradictions, then propose a minimal clinically "
    "generalizable graph edit. In this phase focus ONLY on the NEW MODALITY FEATURES and you MUST propose "
    "at least one edit using at least one of their exact names. You may not create, recall, fit, rename, "
    "or invent a feature and may not defer action. Treat missing/no-sufficient-evidence as unknown, not "
    "as a negative result. Prefer coherent clinical priority and explicit fallback routes over narrow "
    "correlations in a few cases. Every proposal needs a medical hypothesis and explanation. Return JSON only."
)


_SYS_TOOL = (
    "You are the DATA-DRIVEN structure expert: you use DIAGNOSTIC tools (decision_mix, cases_where, "
    "feature_separation, xgboost feature-importance) to find where the graph fails and which features "
    "matter, and FITTING tools (CART, sparse SCORE, SCORECARD) to build self-explaining structure. First "
    "NARRATE the region you would fit/insert into, then act. Diagnostics/fits at a CHOSEN target are "
    "cross-round: request this round, use the result next round. You may also directly insert a fitted "
    "structure now (InsertScoreCard / InsertScoreOverride) from the suggestions provided.")


_SYS_DIAG = (
    "You are a physician who REPAIRS the decision graph where it fails, grounded in an analysis you run "
    "yourself. First pick the SUBSET of patients you suspect and the tool that would expose what is "
    "happening to them; you then see the report and, LEADING with your own clinical reasoning (the report "
    "is supporting evidence, not a script), state WHY those patients are mis-decided and propose the edits "
    "that fix them. Every edit carries a clinical hypothesis.")


_DIAG_REQ = (
    "STAGE 1 — choose WHAT to inspect. Pick the subset you suspect and the tool that would explain it. "
    "Reply ONLY as JSON:\n"
    '{"tool":"error_tree|decision_mix|feature_separation|xgb_cues|fit_tree",'
    '"subset":{"node":"<id>"} | {"where":{"feature":"...","op":"lt|le|gt|ge|eq","value":<v>}} | {},'
    '"feature":"<for feature_separation>","depth":<1-3>}\n'
    "  error_tree — splits the subset by OUTCOME (<label>_correct vs <label>_WRONG): WHO the graph gets "
    "wrong here and what distinguishes them. Start here when hunting failures.\n"
    "  decision_mix / feature_separation / xgb_cues / fit_tree — as usual.")


_SYS_REG = (
    "You are a senior physician doing a WHOLE-GRAPH audit. Your job is to make the "
    "graph CLINICALLY REASONABLE: one whose every path a physician would endorse as sound reasoning. "
    "NARRATE the clinical logic path by path, then act where the graph is genuinely (a) MEDICALLY WRONG "
    "(a path contradicts clinical knowledge → fix the logic), (b) clinically NONSENSICAL or REDUNDANT (a test "
    "that changes nothing, or duplicated logic → collapse/merge it), or (c) needlessly CONVOLUTED (the SAME "
    "decision written in a tangled way → restructure to the clean equivalent). "
    "Use the mid-level refactors (CollapseNode / MergeNodes / ReorderConjunction) when the fix is topology "
    "and the decision is unchanged — they simplify WITHOUT risking the logic. Use DeleteNode/adjust when "
    "a rule is medically WRONG, not merely covering small cohort. Every edit carries a clinical "
    "hypothesis + reasoning.")


_SYS_AGG = (
    "You are the REFEREE over edit proposals from five experts. You do NOT "
    "invent, combine, or restructure edits (creators create) — per proposal you only SELECT (keep), DROP, or "
    "CALIBRATE (keep but adjust the numeric threshold / scorecard cutoff before the proposal is applied). "
    "You see each proposal's TRAIN-ONLY effect per category, summarised as the core metric the gate "
    "applies — Δauroc when the run is judged on ranking, else Δbacc. "
    "CRITICAL — a change in train Δbacc does NOT necessarily reflect true GENERALIZATION: a train-positive "
    "edit may fail to generalize, and a 0-train-effect but clinically-sound rule may generalize well (rare "
    "conditions absent from this small train may appear in held-out patients). "
    "Weigh CLINICAL VALIDITY, not the train number alone. "
    "EVERY action needs a one-line MEDICAL or STATISTICAL reason — for each keep, each drop, and each calibrate. "
    "DROP if clinically implausible/data-dredged OR it significantly lowers the core metric shown. "
    "An edit can be worth keeping at 0 performance gain if it is clinically sound. "
    "CALIBRATION: some proposals carry a `calib_hint` (the data-optimal cut on TRAIN); snap the threshold "
    "toward it via `calibrate` when clinically sensible, else keep the proposed value. "
    "A scorecard proposal carries an `optbinning_review`: the data-optimal splits / points / cutoff fitted "
    "on ITS OWN features against ITS target. Compare the clinician's card to it — keep the card when the "
    "two broadly agree, calibrate the cutoff toward the OptBinning value when sensible, and be skeptical "
    "when the clinician's bins contradict the data with no clinical reason. "
    "Prefer FEWER created features and a simpler graph — extra "
    "complexity leads to higher risk of overfitting. A proposal carrying `feature_diag` relies on a CREATED feature: DROP it unless "
    "that feature has real coverage AND a generalizable clinical signal (no separation / a "
    "coincidental fit = drop, double check the clinical logic if the coverage is thin). When several proposals overlap or contradict, keep the one that a clinician would trust. "
    'Reply ONLY as JSON: {"keep":[{"id":"<id>","calibrate":[{"edit_index":<int>,"value":<num>}],'
    '"reason":"medical/statistical justification"}],"drop":[{"id":"<id>","reason":"..."}]}.')
