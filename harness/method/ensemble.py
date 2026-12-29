"""One proposal round: run the experts in parallel, trial their edits on train, let a referee choose."""
from __future__ import annotations

import ast
import copy
import json
import math
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from harness.engine.edits import InsertScoreCard, InsertScoreOverride
from harness.engine.fit_tools import fit_sparse_score
from harness.engine.ir import TENTATIVE_GATE
from harness.method.expert_datapack import _feature_train_diag, optbinning_review, resolve_requests
from harness.method.expert_io import ORDER, Ctx, ExpertReturn, _WARMUP, _build_proposal
from harness.method.expert_prompts import _SYS_AGG
from harness.method.experts import EXPERTS
from harness.method.proposer import Proposal, _extract_json
from harness.utils.llm import chat, set_label


def trial_line(classes, dacc, dbacc, dauc=None) -> str:
    """Per-class accuracy change, balanced accuracy change and, unless `dauc` is None, AUROC change."""
    line = " · ".join(f"{c} {dacc[c]:+.3f}" for c in classes) + f"  → Δbacc {dbacc:+.3f}"
    flat = abs(dbacc) < 1e-9
    if dauc is not None:
        line += f"  → Δauroc {dauc:+.3f}  [GATE]"
        flat = flat and abs(dauc) < 1e-9
    return line + ("  (0 train effect — judge on clinical merit)" if flat else "")


_REFEREE_RETRIES = 5

_CREATED_NAME = re.compile(r"^[a-z][a-z0-9_]{2,63}$")


def _rewrite_exact_names(value, mapping):
    """Replace every string inside `value` that equals a key of `mapping`."""
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_rewrite_exact_names(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(_rewrite_exact_names(item, mapping) for item in value)
    if isinstance(value, dict):
        return {key: _rewrite_exact_names(item, mapping) for key, item in value.items()}
    return value


def _rewrite_expr_names(expr: str, mapping: dict[str, str]) -> str:
    """Rename the identifiers of a feature expression; unparsable text is returned as is."""
    if not expr or not mapping:
        return expr
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return expr

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):  # noqa: N802 - ast visitor API
            return ast.copy_location(ast.Name(mapping.get(node.id, node.id), node.ctx), node)

    return ast.unparse(Rename().visit(tree))


def _fallback_name(base: str, occupied: set[str]) -> str:
    root = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or "created_feature"
    if not root[0].isalpha():
        root = "feature_" + root
    root = root[:58]
    index = 2
    while f"{root}_{index}" in occupied:
        index += 1
    return f"{root}_{index}"


def _llm_feature_name(spec, conflict, occupied: set[str], model: str | None) -> tuple[str, str]:
    """(new name, "llm" or "fallback"); the fallback appends a number to the old name."""
    system = (
        "You rename one computed clinical feature. Preserve its executable meaning exactly. "
        "Return a concise unique snake_case name that distinguishes aggregation, time window, or "
        "source when relevant. Do not change the feature definition. Return JSON only."
    )
    prompt = json.dumps({
        "requested_name": spec.name,
        "new_feature_definition": spec.to_dict(),
        "conflicting_existing_definition": (
            conflict.to_dict() if hasattr(conflict, "to_dict") else str(conflict)
        ),
        "names_already_used": sorted(occupied),
        "reply_schema": {"name": "unique_snake_case_name"},
    }, ensure_ascii=False)
    try:
        raw = chat(None, system, prompt, model, label="feature-rename")
        candidate = str((_extract_json(raw) or {}).get("name") or "").strip()
        if _CREATED_NAME.fullmatch(candidate) and candidate not in occupied:
            return candidate, "llm"
    except Exception:
        pass
    return _fallback_name(spec.name, occupied), "fallback"


def resolve_feature_names(rets, registry, base_names, model):
    """Rename new features whose name is taken by a different definition, also inside edits and exprs.

    Returns (rets, rename events)."""
    occupied = set(base_names or ()) | set(registry.archive) | set(registry.specs)
    definitions = {name: spec for name, spec in registry.archive.items()}
    events = []
    for ret in rets:
        mapping = {}
        resolved = []
        seen_in_return = {}
        for spec in ret.features:
            old = spec.name
            if old in seen_in_return:
                prior = seen_in_return[old]
                if prior.definition_key() == spec.definition_key():
                    continue
                # one reply defines the name twice: the first definition is kept
                events.append({"expert": ret.name, "old_name": old, "new_name": None,
                               "resolution": "rejected-ambiguous-same-response"})
                continue
            seen_in_return[old] = spec
            conflict = definitions.get(old, "base scalar" if old in occupied else None)
            if conflict is not None and hasattr(conflict, "definition_key"):
                if conflict.definition_key() == spec.definition_key():
                    resolved.append(spec)
                    continue
            if conflict is not None:
                new, source = _llm_feature_name(spec, conflict, occupied, model)
                mapping[old] = new
                spec = replace(spec, name=new)
                events.append({"expert": ret.name, "old_name": old, "new_name": new,
                               "resolution": source})
            occupied.add(spec.name)
            definitions[spec.name] = spec
            resolved.append(spec)

        if mapping:
            resolved = [replace(spec, expr=_rewrite_expr_names(spec.expr, mapping))
                        if spec.kind == "expr" else spec for spec in resolved]
            ret.proposals = _rewrite_exact_names(copy.deepcopy(ret.proposals), mapping)
            ret.fits = _rewrite_exact_names(copy.deepcopy(ret.fits), mapping)
        ret.features = resolved
    return rets, events


def _threshold(old, new):
    """`new` if it can replace the value `old` of an edit, numbers in text converted; raises if it cannot."""
    if isinstance(old, list):
        low, high = (_threshold(0.0, float(v)) for v in new)
        return [low, high]
    if isinstance(old, (int, float, dict)) and not (isinstance(new, dict) and "attr" in new):
        if not isinstance(new, (int, float)):
            new = float(new)
        if not math.isfinite(new):
            raise ValueError(f"{new} is not a threshold")
    return new


def _calibrate(edits: list[dict], calibrations: list[dict]) -> None:
    """Write the referee's new thresholds into the edits; an unusable one keeps the original."""
    for cal in calibrations:
        try:
            edit = edits[int(cal["edit_index"])]
            edit["value"] = _threshold(edit.get("value"), cal["value"])
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            print(f"[referee] calibration dropped ({exc}); shipping the original threshold")


def _ask_referee(prompt: str, model, convos: list) -> list | None:
    """The kept items of the referee's reply; None if every try fails or has the wrong format.

    There are up to _REFEREE_RETRIES tries after the first one; each reply is added to `convos`."""
    for attempt in range(1 + _REFEREE_RETRIES):
        try:
            raw = chat(None, _SYS_AGG, prompt, model, label="aggregate")
        except Exception as exc:
            print(f"[referee] try {attempt + 1} failed ({exc})")
            continue
        convos.append(("aggregate", prompt, raw))
        reply = _extract_json(raw)
        keep = reply.get("keep") if isinstance(reply, dict) else None
        if isinstance(keep, list) and all(isinstance(k, dict) and isinstance(k.get("id"), str)
                                          and isinstance(k.get("calibrate") or [], list) for k in keep):
            return keep
        print(f"[referee] try {attempt + 1} has the wrong format")
    return None


def run_ensemble(ctx: Ctx, registry, train, val=None):
    """Returns (proposals, convos, summary, request pool of the next round, feature-name events).

    Proposals are tried on `train`; new features are also computed on `val`. Raises if every expert failed."""
    active = {n: f for n, f in EXPERTS.items()
              if not (n == "feature" and (ctx.seed or 0) < _WARMUP)}   # no feature expert in the first _WARMUP steps
    rets, failed = [], 0
    with ThreadPoolExecutor(max_workers=len(active)) as tp:
        def _labeled(name, fn):
            set_label(name)
            return fn(ctx)
        futs = {tp.submit(_labeled, name, fn): name for name, fn in active.items()}
        for fut in as_completed(futs):
            try:
                rets.append(fut.result())
            except Exception:
                # a failed expert returns nothing; the traceback goes to stderr
                traceback.print_exc(file=sys.stderr)
                rets.append(ExpertReturn(futs[fut]))
                failed += 1
    if failed == len(active):
        raise RuntimeError("every expert call failed in this step; see the tracebacks above")
    rets.sort(key=lambda r: ORDER.index(r.name) if r.name in ORDER else 9)
    convos = [(k, p, r) for ret in rets for (k, p, r) in ret.convo]
    rets, feature_name_events = resolve_feature_names(
        rets, registry, ctx.feature_names, ctx.model
    )

    # results of this round's requests, shown to the experts in the next round; recalled candidates are
    # only described here, one is computed when a graph first branches on it
    all_reqs = [rq for ret in rets for rq in ret.requests]
    new_pool = resolve_requests(ctx, all_reqs) if all_reqs else {}

    budget = ctx.feature_budget          # created features in total; 0 = no cap
    cap = ctx.craft_cap                  # new features per round; 0 = no cap
    injected = 0
    for ret in rets:
        for spec in ret.features:
            created_count = sum(1 for current in registry.specs.values()
                                if current.kind != "external")
            if ((cap > 0 and injected >= cap) or (budget > 0 and created_count >= budget)
                    or spec.name in registry.specs or spec.name in ctx.feature_names):
                continue
            registry.add(spec)
            # an agg feature reads case.history[stream], so the stream is attached first
            if ctx.broker is not None and spec.kind == "agg" and spec.stream:
                ctx.broker.restore_streams([spec.stream])
            registry.inject_one(spec, *((train, val) if val is not None else (train,)))
            injected += 1

    pool = []
    for ret in rets:
        for i, p in enumerate(ret.proposals):
            pool.append({"id": f"{ret.name}-{i}", "source": ret.name, "hypothesis": p["hypothesis"],
                         "edits": p["edits"], "explanation": p.get("explanation", ""), "built": None,
                         "calib": p.get("calib", "")})
        for j, fr in enumerate(ret.fits):
            fitted = fit_sparse_score(train, fr["features"], fr["decision"])
            if fitted:
                terms, bias = fitted
                prop = Proposal([InsertScoreOverride(terms, bias, fr["decision"], fr.get("concept"))],
                                f"fitted score → {fr['decision']} on {'/'.join(fr['features'])}",
                                "data-fit L1 linear rule", ret.name, "group")
                pool.append({"id": f"{ret.name}-fit{j}", "source": ret.name,
                             "hypothesis": prop.hypothesis, "edits": None, "built": prop})

    # trial on train: change in per-class accuracy, balanced accuracy and, for an auroc gate, AUROC
    labels = {c.id: c.label for c in ctx.train}
    classes = sorted(set(ctx.decisions) - {TENTATIVE_GATE})
    n_by = {c: sum(1 for l in labels.values() if l == c) for c in classes}
    before_c = {c: sum(1 for r in ctx.train_results if labels.get(r.id) == c and r.correct) for c in classes}
    gate = getattr(ctx, "gate", None)
    rank_gate = gate is not None and getattr(gate, "metric", "bacc") == "auroc"
    base_auc = gate.edge_auroc(ctx.graph, train) if rank_gate else None
    scored = []
    for item in pool:
        prop = _build_proposal(item, ctx.decisions)
        if prop is None:
            continue
        try:
            ct = ctx.ev.evaluate(prop.apply(ctx.graph), train)
        except Exception:
            continue
        after_c = {c: sum(1 for r in ct if labels.get(r.id) == c and r.correct) for c in classes}
        dacc = {c: ((after_c[c] - before_c[c]) / n_by[c] if n_by[c] else 0.0) for c in classes}
        dbacc = sum(dacc.values()) / len(classes) if classes else 0.0
        item["_prop"] = prop
        dauc = None
        if rank_gate:
            try:
                dauc = gate.edge_auroc(prop.apply(ctx.graph), train) - base_auc
            except Exception:
                dauc = None
        item["trial"] = trial_line(classes, dacc, dbacc, dauc)
        scored.append(item)
    # an edit on the edge scheduled for purification skips the referee and is returned first
    forced = []
    if ctx.purify_edge:
        want = (ctx.purify_edge["on_node"], ctx.purify_edge["on_branch"])
        for it in list(scored):
            if any(isinstance(e, InsertScoreCard) and (e.on_node, e.on_branch) == want
                   for e in it["_prop"].edits):
                forced.append(it["_prop"])
                scored.remove(it)
                break
    if not scored:
        return (forced, convos,
                ("forced purification only" if forced else "no valid proposals"),
                new_pool, feature_name_events)

    catalog = []
    for it in scored:
        desc = it["_prop"].describe()
        c = {"id": it["id"], "source": it["source"], "hypothesis": it["hypothesis"],
             "explanation": it.get("explanation", "")[:200] if isinstance(it.get("explanation"), str) else "",
             "edit": desc, "train_trial": it["trial"]}
        if it.get("calib"):
            c["calib_hint"] = it["calib"]
        # train distribution of the created features this edit uses
        used = [n for n in registry.specs if n in desc]
        if used:
            c["feature_diag"] = "; ".join(f"{n}: {_feature_train_diag(registry.specs[n], train)}" for n in used)
        # OptBinning fit on the same features and target as a proposed scorecard
        for e in it["_prop"].edits:
            if isinstance(e, InsertScoreCard):
                feats = [b.get("feature") for b in e.bins if b.get("feature")]
                rev = optbinning_review(train, feats, e.decision)
                if rev:
                    c["optbinning_review"] = rev
                break
        catalog.append(c)
    agg_prompt = (getattr(ctx, "task_brief", "")
                  + f"Decisions allowed: {sorted(ctx.decisions)}\n\nTRAIN snapshot:\n{ctx.snapshot_str}\n\n"
                  f"Proposals (each trial-applied on TRAIN):\n{json.dumps(catalog, ensure_ascii=False, indent=2)}")
    keep = _ask_referee(agg_prompt, ctx.model, convos)
    if keep is None:
        summary = "referee reply unusable, step skipped"
        if forced:
            summary = f"forced purification (referee bypassed) + {summary}"
        return forced, convos, summary, new_pool, feature_name_events

    by_id = {it["id"]: it for it in scored}
    final, keeplog = [], []
    for k in keep:
        it = by_id.get(k.get("id"))
        if it is None:
            continue
        if it.get("edits") is not None:
            _calibrate(it["edits"], k.get("calibrate") or [])
            it["built"] = None
        prop = _build_proposal(it, ctx.decisions)
        if prop is None:
            continue
        final.append(prop)
        keeplog.append(f"{it['id']}({it['source']}): {str(k.get('reason') or '')[:80]}")
    summary = ("keep " + " | ".join(keeplog)) if keeplog else "referee kept nothing"
    if forced:
        summary = f"forced purification (referee bypassed) + {summary}"
    return forced + final, convos, summary, new_pool, feature_name_events
