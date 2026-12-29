"""The experts: one function per expert, each returning an ExpertReturn; EXPERTS maps name to function."""
from __future__ import annotations

import json

from harness.dataset.data_capabilities import render_capability_profile
from harness.engine import diagnose
from harness.engine.ir import TENTATIVE_GATE
from harness.method.expert_datapack import _threshold_feedback, purify_task_block
from harness.method.expert_io import Ctx, ExpertReturn, _parse_raw, _parse_requests
from harness.method.expert_prompts import (_attrs, _DIAG_REQ, _SYS_DIAG, _SYS_FEAT, _SYS_HEUR,
                                      _SYS_MULTIMODAL_INTEGRATE, _SYS_MULTIMODAL_REQUEST,
                                      _SYS_REG, _SYS_TOOL, _base, _feature_note, _pool_block,
                                      _reply, examples_block)
from harness.method.proposer import (_DEFER_VOCAB, _REFACTOR_VOCAB, _SCORECARD_VOCAB, _VOCAB,
                                     _extract_json)
from harness.utils.llm import chat


def expert_heuristic(ctx: Ctx) -> ExpertReturn:
    convo = []
    top = (ctx.datapack or {}).get("top_splits", "")
    recall_hint = ("\nACQUIRE (cross-round): if ONE clinically-decisive signal is NOT among the attributes "
                   'above, request it via a {"kind":"recall","target":"<clinical name>","rationale":"..."} '
                   "request — at most ONE recall per round, so ask for the signal that matters most. The "
                   "feature expert resolves it against the real columns; do not branch on a name that is "
                   "not listed above.") if ctx.broker is not None else ""
    lab = "Δauroc" if getattr(ctx.gate, "metric", "bacc") == "auroc" else "Δbacc"
    p = (_base(ctx) + f"\nπ reads these attributes: {_attrs(ctx)}\n"
         + (f"\nHIGH-YIELD CANDIDATE SPLITS (top {lab} on TRAIN — leads, not orders):\n{top}\n" if top else "")
         + recall_hint
         + "\n" + _VOCAB + "\n\n" + _SCORECARD_VOCAB + "\n\n"
         + _reply(narrate=False, requests_hint="recall"))
    r = chat(None, _SYS_HEUR, p, ctx.model, label="heuristic")
    convo.append(("heuristic", p, r))
    data = _extract_json(r) or {}
    props, _, _ = _parse_raw(data, ctx.decisions)
    for pp in props:
        hint = _threshold_feedback([pp], ctx.train)
        if hint.strip():
            pp["calib"] = hint.strip()
    # at most one recall per round
    requests = [r for r in _parse_requests(data) if r.get("kind") == "recall"][:1]
    return ExpertReturn("heuristic", proposals=props, requests=requests, convo=convo)


def expert_feature(ctx: Ctx) -> ExpertReturn:
    convo = []
    capability = ("\n" + render_capability_profile(ctx.capabilities, ctx.streams) + "\n"
                  if ctx.capabilities else "")
    recall_hint = ("\nACQUIRE (cross-round): if a clinically-decisive signal is NOT among the attributes, "
                   'request it via a {"kind":"recall","target":"<clinical name>","rationale":"..."} request; '
                   "the nearest real columns arrive next round.") if ctx.broker is not None else ""
    p = (_base(ctx) + f"\nπ reads these attributes: {_attrs(ctx)}\n"
         + capability
         + _pool_block(ctx.pool, ["recall"])
         # None = no cap
         + _feature_note(ctx.streams, _attrs(ctx),
                         (ctx.feature_budget - ctx.created_n) if ctx.feature_budget > 0 else None)
         + recall_hint + "\n\n"
         + _VOCAB + "\n\n" + _SCORECARD_VOCAB + "\n\n"
         + _reply(narrate=True, feature=True, requests_hint="recall"))
    system = _SYS_FEAT
    if ctx.capabilities:
        system += (" Treat the database capability profile as a hard availability boundary and never "
                   "invent an unavailable modality.")
    r = chat(None, system, p, ctx.model, label="feature")
    convo.append(("feature", p, r))
    data = _extract_json(r) or {}
    props, feats, fits = _parse_raw(data, ctx.decisions)
    return ExpertReturn("feature", narration=(data.get("narration") or "")[:1500],
                        proposals=props, features=(feats[:ctx.craft_cap] if ctx.craft_cap > 0 else feats),
                        fits=fits,
                        requests=_parse_requests(data), convo=convo)


def expert_multimodal_request(*, task: str, decisions, graph, prior_requests,
                              modality: str, number: int, model: str | None,
                              request_guidance=(), request_schema_extra=None) -> ExpertReturn:
    """Interpret the current graph and ask `number` questions about one modality."""
    prompt = json.dumps({
        "task": task,
        "allowed_decisions": list(decisions),
        "available_modality": modality,
        "current_graph": graph.to_dict() if hasattr(graph, "to_dict") else graph,
        "existing_multimodal_variables_do_not_repeat_or_paraphrase": list(prior_requests or []),
        "number_of_new_requests": int(number),
        "instructions": [
            "First explicitly interpret the current graph: entry point, clinical priority order, major "
            "routes to each decision, and missing-data fallbacks. Then state the information gap.",
            "Treat every existing multimodal variable as already available even if it is currently inactive. "
            "Do not request the same clinical concept under a synonym or a narrower paraphrase.",
            "Request exactly number_of_new_requests questions.",
            "In each rationale identify the affected graph region and how the answer categories could change routing.",
            "Use binary evidence or one small mutually-exclusive categorical schema.",
        ] + list(request_guidance or ()),
        "reply_schema": {
            "narration": "explicit current-graph interpretation followed by the unresolved clinical gap",
            "requests": [{
                "feature_name": "concise_snake_case_name",
                "question": "evidence question, never a treatment-label question",
                "schema": "binary|categorical",
                "categories": ["closed", "categories"],
                "aggregation": "evidence_priority|latest_non_missing",
                "rationale": "medical graph gap plus intended routing consequence",
                **dict(request_schema_extra or {}),
            }],
        },
    }, indent=2)
    raw = chat(None, _SYS_MULTIMODAL_REQUEST, prompt, model, label="multimodal-request")
    data = _extract_json(raw) or {}
    narration = str(data.get("narration") or "").strip()
    if not narration:
        raise RuntimeError("multimodality request expert must explicitly interpret the current graph")
    questions = [item for item in (data.get("requests") or []) if isinstance(item, dict)]
    return ExpertReturn(
        "multimodal", narration=narration[:3000],
        questions=questions, convo=[("multimodal-request", prompt, raw)],
        system_prompt=_SYS_MULTIMODAL_REQUEST,
    )


def expert_multimodal_integrate(*, graph, specs, train, decisions,
                                model: str | None, seed: int = 0) -> ExpertReturn:
    """Propose graph edits that use the newly materialized modality features; raises if there are none."""
    import random
    from harness.engine.runtime import Evaluator

    names = {spec.name for spec in specs}
    if not names:
        raise ValueError("multimodal integration requires at least one new modality feature")
    ev = Evaluator()
    results = ev.evaluate(graph, train)
    wrong = [result for result in results if not result.correct]
    ctx = Ctx(
        graph=graph,
        decisions=set(decisions),
        streams=[],
        feature_names=sorted(graph.feature_refs() | names),
        wrong=wrong,
        train_results=results,
        train=train,
        snapshot_str=diagnose.snapshot(results, graph),
        examples=examples_block(graph, wrong, random.Random(seed + 1), [], k=10),
        ev=ev,
        model=model,
        seed=seed,
    )
    distributions = {}
    for spec in specs:
        table = {}
        for case in train:
            value = case.features.get(spec.name)
            key = "<MISSING>" if value is None else str(value)
            table.setdefault(key, {}).setdefault(case.label, 0)
            table[key][case.label] += 1
        distributions[spec.name] = {
            "question": spec.question,
            "categories": list(spec.categories),
            "train_counts_by_label": table,
        }
    prompt = (
        _base(ctx)
        + "\nNEW MODALITY FEATURES (your edit must use at least one exact name):\n"
        + json.dumps(distributions, ensure_ascii=False, indent=2)
        + "\n\nThese TRAIN distributions are supporting evidence, not orders. Sparse support alone is not "
          "enough; the edit must have defensible medical logic and safe missing-data behavior.\n\n"
        + _VOCAB + "\n\n" + _SCORECARD_VOCAB
        + '\n\nReply ONLY as JSON: {"narration":"explicit interpretation of the CURRENT graph entry, '
          'priority order, major decision routes, and missing fallbacks, followed by where the new modality features fit",'
          '"proposals":[{"hypothesis":"medical cause","explanation":"why this modality evidence belongs '
          'at this graph location and how missing/other categories fall back","edits":[{...}]}]}. '
          'The proposals array is REQUIRED and must contain at least one valid edit. Do not return '
          'features, fits, or requests.'
    )
    raw = chat(None, _SYS_MULTIMODAL_INTEGRATE, prompt, model, label="multimodal-integrate")
    data = _extract_json(raw) or {}
    narration = str(data.get("narration") or "").strip()
    if not narration:
        raise RuntimeError("multimodality integration expert must explicitly interpret the current graph")
    parsed, _, _ = _parse_raw(data, set(decisions))

    def uses_new_feature(value) -> bool:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"attr", "feature", "value_attr"} and item in names:
                    return True
                if uses_new_feature(item):
                    return True
        elif isinstance(value, list):
            return any(uses_new_feature(item) for item in value)
        return False

    focused = [item for item in parsed if uses_new_feature(item.get("edits", []))]
    if not focused:
        raise RuntimeError(
            "multimodality integration expert must propose an edit using a new modality feature"
        )
    return ExpertReturn(
        "multimodal", narration=narration[:3000],
        proposals=focused, convo=[("multimodal-integrate", prompt, raw)],
        system_prompt=_SYS_MULTIMODAL_INTEGRATE,
    )


def expert_tool(ctx: Ctx) -> ExpertReturn:
    """Proposes scorecards, fitted linear scores and CART requests."""
    convo = []
    req_doc = ('cart" (target=node id; +optional "depth") | "score" (+ "features":[...], "decision")')
    p = (_base(ctx) + f"\nπ reads these attributes: {_attrs(ctx)}\n"
         + _pool_block(ctx.pool, ["cart", "score"])
         + "\nBuild SELF-EXPLAINING structure from the wrong cases. When several features additively raise "
           "risk toward ONE decision, PROPOSE a full ≥3-bin InsertScoreCard (pick the features, the target "
           "decision, per-bin splits+points from your clinical judgement, and a cutoff) — the aggregator will "
           "receive an OptBinning fit of your exact features against your target and calibrate your card "
           "toward the data-optimal cut. You may also propose a fitted linear `fits` rule.\n\n"
         + _VOCAB + "\n\n" + _SCORECARD_VOCAB + "\n\n"
         + _reply(narrate=True, requests_hint=req_doc, fit_hint=True))
    if ctx.purify_edge:
        p += purify_task_block(ctx.purify_edge)
    r = chat(None, _SYS_TOOL, p, ctx.model, label="tool")
    convo.append(("tool", p, r))
    data = _extract_json(r) or {}
    props, _, fits = _parse_raw(data, ctx.decisions)
    return ExpertReturn("tool", narration=(data.get("narration") or "")[:1500],
                        proposals=props, fits=fits, requests=_parse_requests(data), convo=convo)


def expert_diagnose(ctx: Ctx) -> ExpertReturn:
    """Two LLM calls: choose a case subset and a diagnostic tool, then read the report and propose edits."""
    convo = []
    p1 = _base(ctx) + f"\nπ reads these attributes: {_attrs(ctx)}\n\n" + _DIAG_REQ
    r1 = chat(None, _SYS_DIAG, p1, ctx.model, label="diagnose")
    convo.append(("diagnose-request", p1, r1))
    req = _extract_json(r1) or {}
    try:
        desc, fb = diagnose.run_diagnostic(req, ctx.train_results, ctx.feature_names)
    except Exception as ex:
        desc, fb = "(failed)", f"diagnostic failed: {ex}"
    p2 = (_base(ctx) + f"\nπ reads these attributes: {_attrs(ctx)}\n"
          + f"\nSTAGE 2 — the diagnostic you requested on subset: {desc}\nReport:\n{fb}\n"
          + "\nCombine this report with your reading of the CURRENT graph: state the hypothesis for why "
            "this subset is mis-decided, then propose the edits that fix it.\n\n"
          + _VOCAB + "\n\n" + _SCORECARD_VOCAB + "\n\n"
          + _reply(narrate=True, fit_hint=True))
    r2 = chat(None, _SYS_DIAG, p2, ctx.model, label="diagnose")
    convo.append(("diagnose-edit", p2, r2))
    data = _extract_json(r2) or {}
    props, _, fits = _parse_raw(data, ctx.decisions)
    return ExpertReturn("diagnose", narration=(data.get("narration") or "")[:1500],
                        proposals=props, fits=fits, convo=convo)


def expert_regularizer(ctx: Ctx) -> ExpertReturn:
    convo = []
    p = (_base(ctx) + "\n"
         + "Audit the WHOLE graph, then propose regularizing edits acting on exactly what you flag "
           "(name node ids). Bundle the edits of one restructuring into a single proposal.\n\n"
         + _REFACTOR_VOCAB + "\n\n" + _VOCAB + "\n\n" + _SCORECARD_VOCAB
         + "\n(If a scorecard node has a redundant/nonsensical criterion, RemoveBin it.)"
         + (("\n\n" + _DEFER_VOCAB) if TENTATIVE_GATE in ctx.decisions else "") + "\n\n"
         + _reply(narrate=True))
    r = chat(None, _SYS_REG, p, ctx.model, label="regularizer")
    convo.append(("regularizer", p, r))
    data = _extract_json(r) or {}
    props, _, fits = _parse_raw(data, ctx.decisions)
    return ExpertReturn("regularizer", narration=(data.get("narration") or "")[:2000],
                        proposals=props, fits=fits, convo=convo)


EXPERTS = {"heuristic": expert_heuristic, "feature": expert_feature,
           "tool": expert_tool, "diagnose": expert_diagnose, "regularizer": expert_regularizer}
