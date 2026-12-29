"""Search loop: experts propose edits, the edits are applied one at a time, and one graph is selected at the end.

An edit is accepted when the train score does not drop; the validation score ranks graphs for delivery.
The loop runs `max_steps` rounds, or stops when the best val score has not improved for `patience` rounds.
No score is computed on the sealed cases before the loop has ended.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from harness.engine import diagnose
from harness.method import ensemble, expert_datapack, expert_io, expert_prompts
from harness.engine.runtime import Evaluator
from harness.method.features import (FeatureRegistry, FeatureSpec, missing_graph_features,
                       referenced_spec_names, serialized_spec_closure)
from harness.method.gate import Gate
from harness.method.program_delivery import SHIP_MARGIN, select_delivery
from harness.engine.ir import TENTATIVE_GATE, DecisionGraph
from harness.engine.monitor import Ledger
from harness.method.proposer import Proposal
from harness.utils.run_spec import RunSpec
from harness.method.split_manager import SplitManager
from harness.method.stepbuffer import StepBuffer
from harness.engine.runtime import Validator

_SHIP_K = 20               # max graphs in the delivery queue
_CREATED_BENCH = 20        # max unreferenced created features kept, newest first
PURIFY_TAIL = 10           # with purify_at = 0, purification covers the last N steps


def _graph_hash(g) -> str:
    # concept and topology text do not count
    payload = g.to_dict()
    payload.pop("topology_idea", None)
    for node in payload.get("nodes", {}).values():
        node.pop("concept", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _referenced_specs(pi, specs) -> dict:
    """{name: spec dict} of the features a graph references, plus what their expressions depend on."""
    archive = {}
    for name, raw in specs.items():
        if isinstance(raw, FeatureSpec):
            archive[name] = raw
            continue
        value = dict(raw)
        value.setdefault("name", name)
        archive[name] = FeatureSpec(**{
            key: val for key, val in value.items()
            if key in FeatureSpec.__dataclass_fields__
        })
    return serialized_spec_closure(pi, archive)


class ShipQueue:
    """Up to k distinct graphs within `margin` of the best val score (ties: fewer nodes, then earlier step)."""
    def __init__(self, k=_SHIP_K, margin=SHIP_MARGIN):
        self.k, self.margin, self.best = k, margin, -1.0
        self.entries = []                      # [{val, pi, specs, required_specs, nodes, step, hash}]
        self.pi1 = None                        # first accepted graph (step >= 0), stored outside the queue

    def _prune(self):
        thr = self.best - self.margin - 1e-12
        self.entries = [e for e in self.entries if e["val"] >= thr]
        self.entries.sort(key=lambda e: (-e["val"], e["nodes"], e["step"]))
        self.entries = self.entries[:self.k]

    def push(self, val, pi, specs, step):
        if val > self.best:
            self.best = val
        h = _graph_hash(pi)
        if step >= 0 and self.pi1 is None:
            snap = _referenced_specs(pi, specs)
            self.pi1 = {"val": round(float(val), 4), "pi": pi.to_dict(), "specs": snap,
                        "required_specs": sorted(snap), "nodes": len(pi.nodes), "step": step, "hash": h, "pi1": True}
        existing = next((e for e in self.entries if e["hash"] == h), None)
        if existing is not None:
            existing["pi"] = pi.to_dict()
        else:
            snapshot = _referenced_specs(pi, specs)
            self.entries.append({"val": round(float(val), 4), "pi": pi.to_dict(),
                                 "specs": snapshot,
                                 "required_specs": sorted(snapshot),
                                 "nodes": len(pi.nodes), "step": step, "hash": h})
        self._prune()

    def to_list(self):
        return self.entries

    @classmethod
    def from_list(cls, lst, k=_SHIP_K, margin=SHIP_MARGIN, pi1=None):
        q = cls(k, margin)
        q.entries = [dict(e) for e in lst]
        q.best = max((e["val"] for e in q.entries), default=-1.0)
        q.pi1 = dict(pi1) if pi1 else None
        return q


def _decision_space(spec: RunSpec) -> set:
    """Task decisions, plus the tentative-decision sentinel when the run allows it."""
    return set(spec.decisions) | ({TENTATIVE_GATE} if spec.allow_abstain else set())


class Orchestrator:
    def __init__(self, spec: RunSpec, splits: SplitManager, pi0: DecisionGraph,
                 ledger_path: str, checkpoint_path: str | None = None,
                 resume: bool = False, on_val=None, cfg=None, universe=None,
                 feature_budget: int = 0, multimodal=None) -> None:
        self.on_val = on_val                          # on_val(step, val, graph dict, accepted rows, proposal rows)
        self.spec = spec
        self.splits = splits
        self.pi0 = pi0
        self.ev = Evaluator()
        self.validator = Validator(decisions=_decision_space(spec))
        self.gate = Gate(splits.val, train=list(splits.train),
                         metric=spec.val_metric, decisions=list(spec.decisions))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.resume = resume and bool(self.checkpoint_path and self.checkpoint_path.exists())
        self.ledger = Ledger(ledger_path, resume=self.resume)
        self.buffer = StepBuffer()
        self.registry = FeatureRegistry()          # features added during the run: created, recalled, external
        # raw scalar names: the schema plus anything found in the train and val cases
        self._base_features = set(spec.feature_schema)
        for case in list(splits.train) + list(splits.val):
            self._base_features.update(case.features)
        # recall of raw streams on demand; None without a universe
        self.broker = None
        if universe and cfg is not None:
            from harness.method.recall import FeatureBroker
            development = list(splits.train) + list(splits.val)
            self.broker = FeatureBroker(cfg, universe, splits,
                                        [c.id for c in development], self.registry,
                                        budget=feature_budget)
        self._pool = {}                            # resolved requests of the previous round
        self._purified: set = set()                # (node, branch) edges already purified
        self._diag = []                            # accepted edits with val scores, for edit_history.json
        self._run_dir = Path(ledger_path).parent
        self.convo_path = Path(ledger_path).parent / "conversations.jsonl"
        if not self.resume:
            self.convo_path.unlink(missing_ok=True)
        self.multimodal = multimodal               # MultimodalManager or None

    def _created_feature_count(self) -> int:
        return sum(1 for spec in self.registry.specs.values() if spec.kind != "external")

    def _save_ckpt(self, pi, ship_q, step, best_val, patience):
        if self.checkpoint_path:
            self.checkpoint_path.write_text(json.dumps(
                {"schema_version": 2, "pi": pi.to_dict(), "ship_q": ship_q.to_list(), "ship_pi1": ship_q.pi1, "step": step,
                 "best_val": best_val, "patience": patience,
                 "spec_archive": {name: spec.to_dict()
                                  for name, spec in self.registry.archive.items()},
                 "active_spec_names": list(self.registry.specs), "trace": self._diag}))

    def _materialize_on_demand(self, graph) -> None:
        """Materialize the features this graph references that recall has described (exact names only)."""
        if self.broker is None:
            return
        described = getattr(self.broker, "described", None)
        if not described:
            return
        missing = missing_graph_features(graph, self.registry.archive, self._base_features)
        wanted = sorted(missing & set(described))
        if wanted:
            self.broker.materialize(wanted)

    def _assert_graph_specs(self, graph) -> None:
        self._materialize_on_demand(graph)
        missing = missing_graph_features(graph, self.registry.archive, self._base_features)
        if missing:
            raise RuntimeError(
                "graph references features with no base scalar or FeatureSpec: "
                + ", ".join(sorted(missing))
            )

    def _purify_from(self) -> int:
        """First step with purification: `purify_at`, or the last PURIFY_TAIL steps when it is 0."""
        if self.spec.purify_at:
            return self.spec.purify_at
        return max(1, self.spec.max_steps - PURIFY_TAIL)

    def _purify_edge(self, step: int, graph, train):
        """The least pure edge not purified yet, or None when nothing is due at this step.

        At most one edge per step and `purify_max` per run.
        """
        if not self.spec.purify_edges:
            return None
        if step < self._purify_from() or len(self._purified) >= self.spec.purify_max:
            return None
        ranked = expert_datapack.impure_edges(graph, train, self.ev)
        for edge in ranked:
            if (edge["on_node"], edge["on_branch"]) not in self._purified:
                self._purified.add((edge["on_node"], edge["on_branch"]))
                self.ledger.append(dict(
                    step=step, action="purify-edge",
                    hypothesis=f"edge ({edge['on_node']},{edge['on_branch']}) -> {edge['decision']} "
                               f"is {edge['purity']:.0%} pure over {edge['support']} train cases",
                    explanation=f"{edge['wrong_here']} cases arrive here but belong elsewhere",
                    edit="mandatory InsertScoreCard on this edge", target=edge["on_node"],
                    val_before=None, val_after=None, wins=0, losses=0,
                    accepted=None,
                    purity=edge["purity"], support=edge["support"], wrong_here=edge["wrong_here"]))
                return edge
        return None

    def _restore_checkpoint_specs(self, checkpoint: dict, graph) -> None:
        raw_archive = checkpoint.get("spec_archive") or {}
        if not raw_archive:  # checkpoint without a spec archive
            for entry in checkpoint.get("ship_q", []):
                raw_archive.update(entry.get("specs") or {})
        self.registry.restore_archive(raw_archive)
        required = referenced_spec_names(graph, self.registry.archive)
        active = set(checkpoint.get("active_spec_names") or required) | required
        for name in self.registry.archive:  # archive order = expr dependency order
            if name in active:
                self.registry.activate(name)
        if self.broker is not None:
            self.broker.restore_streams([
                spec.stream for spec in self.registry.specs.values()
                if spec.kind == "agg" and spec.stream
            ])
        for cases in (self.splits.train, self.splits.val):
            self.registry.inject(cases)
        self._assert_graph_specs(graph)

    def _release_idle(self, pi, train, val) -> list[str]:
        """Drop features the graph does not reach, except external ones; returns their names.

        With prune_unused_features off, the newest _CREATED_BENCH created features stay.
        """
        dropped = []
        idle_created, idle_reactive = [], []
        for name, s in self.registry.specs.items():
            if s.kind == "external" or self.registry.uses(name, pi):
                continue
            (idle_created if s.source == "created" else idle_reactive).append(name)
        if self.spec.prune_unused_features:
            dropped = idle_created + idle_reactive
        else:
            dropped = idle_created[:max(0, len(idle_created) - _CREATED_BENCH)] + idle_reactive
        for name in dropped:
            self.registry.drop(name, train, val)
        return dropped

    def run(self, verbose: bool = True):
        train, val = self.splits.train, self.splits.val
        pi = self.pi0.copy()
        ship_q = ShipQueue()
        start_step = 0
        if self.resume:
            ck = json.loads(self.checkpoint_path.read_text())
            pi = DecisionGraph.from_dict(ck["pi"])
            start_step, best_val, patience = ck["step"] + 1, ck["best_val"], ck["patience"]
            if ck.get("ship_q"):
                ship_q = ShipQueue.from_list(ck["ship_q"], pi1=ck.get("ship_pi1"))
            self._diag = ck.get("trace", [])
            self._restore_checkpoint_specs(ck, pi)
            if verbose:
                print(f"[resume] from step {start_step} (best_val {best_val:.3f}, {len(ship_q.entries)} candidates)")
        if not self.resume:
            best_val = self.gate.score(pi)
            ship_q.push(best_val, pi, {}, -1)           # step -1 = initial graph
            patience = 0
        val_of = lambda g: self.ev.score(self.ev.evaluate(g, val))   # balanced accuracy

        def log(step, action, p, gr, accepted=None):
            self.ledger.append(dict(
                step=step, action=action, hypothesis=p.hypothesis, explanation=p.explanation,
                edit=p.describe(), target=p.target, n_actions=len(p.edits),
                val_before=round(gr.val_before, 4) if gr else None,
                val_after=round(gr.val_after, 4) if gr else None,
                wins=gr.wins if gr else 0, losses=gr.losses if gr else 0,
                accepted=(action == "accept") if accepted is None else accepted))

        for step in range(start_step, self.spec.max_steps):
            ctx_purify = False                        # True when a purification card was requested this step
            forced_l1 = []                            # fitted purification edit
            if self.multimodal is not None:
                self.multimodal.start_due(step, pi)
                multimodal_proposals = self.multimodal.activate_due(
                    step, pi, self.registry, train, val, _decision_space(self.spec))
            else:
                multimodal_proposals = []
            cur = self.ev.evaluate(pi, train)

            # the experts run in parallel on the same context, then the referee keeps a subset of their edits
            import random
            feat_names = list(self.spec.feature_schema) + [
                n for n in self.registry.names() if n not in self.spec.feature_schema]
            wrong = [r for r in cur if not r.correct]
            rng = random.Random(step + 1)
            ctx = expert_io.Ctx(graph=pi, decisions=_decision_space(self.spec),
                streams=self.spec.history_streams, feature_names=feat_names, wrong=wrong,
                train_results=cur, train=train, gate=self.gate,
                snapshot_str=diagnose.snapshot(cur, pi, self.gate, train),
                examples=expert_prompts.examples_block(pi, wrong, rng, self.spec.history_streams),
                ev=self.ev, model=self.spec.model, seed=step, broker=self.broker,
                pool=self._pool, feature_budget=self.spec.feature_budget,
                craft_cap=self.spec.craft_cap,
                created_n=self._created_feature_count(),
                capabilities=self.spec.data_capabilities,
                titles=(getattr(self.broker, "titles", None) or {}),
                topology_guidance=self.spec.topology_guidance,
                task_brief=self.spec.brief())
            edge = self._purify_edge(step, pi, train)
            # scorecard: the tool expert designs the card; l1 / cart: fitted here on the edge's train cases
            ctx.purify_edge = edge if self.spec.purify_method == "scorecard" else None
            ctx_purify = ctx.purify_edge is not None
            if edge is not None and self.spec.purify_method in ("l1", "cart"):
                fit = (expert_datapack.fit_purifying_tree if self.spec.purify_method == "cart"
                       else expert_datapack.fit_purifying_score)
                fitted = fit(pi, train, self.ev, edge, feat_names)
                if fitted is not None:
                    edit, target, n = fitted
                    forced_l1 = [Proposal([edit],
                        f"{self.spec.purify_method} on the {n} train cases reaching "
                        f"({edge['on_node']},{edge['on_branch']}) diverts the "
                        f"{edge['wrong_here']} that belong to {target}",
                        f"edge was {edge['purity']:.0%} pure; fitted on its own traffic, not proposed",
                        f"purify-{self.spec.purify_method}", "group")]
            ctx.datapack = expert_datapack.build_datapack(ctx)
            proposals, ens_convos, ens_summary, self._pool, feature_name_events = ensemble.run_ensemble(
                ctx, self.registry, train, val)
            for event in feature_name_events:
                renamed = event.get("new_name")
                resolution = event.get("resolution", "")
                self.ledger.append(dict(
                    step=step,
                    action="rename-feature-collision" if renamed else "reject-feature-collision",
                    hypothesis="preserve distinct feature definitions under unique run-local names",
                    explanation=(f"{event.get('expert')} proposed duplicate name "
                                 f"{event.get('old_name')!r}; resolution={resolution}"),
                    edit=(f"{event.get('old_name')} -> {renamed}" if renamed
                          else f"reject ambiguous duplicate {event.get('old_name')}"),
                    target="feature", n_actions=0, val_before=None, val_after=None,
                    wins=0, losses=0, accepted=bool(renamed)))
            self.ledger.append(dict(step=step, action="ensemble", hypothesis=ens_summary[:400],
                explanation="", edit=f"{len(proposals)} curated edits", target="ensemble",
                n_actions=len(proposals), val_before=None, val_after=None, wins=0, losses=0,
                accepted=True))
            with self.convo_path.open("a") as f:
                for kind, prompt, resp in ens_convos:
                    f.write(json.dumps({"step": step, "kind": kind, "prompt": prompt, "response": resp}) + "\n")

            # order: fitted purification, purification card, multimodal edits, the rest
            proposals = (forced_l1 + proposals[:1] + multimodal_proposals + proposals[1:]
                         if ctx_purify else forced_l1 + multimodal_proposals + proposals)
            improved = False

            for p in proposals:
                if p.signature() in self.buffer.skip:
                    continue
                try:
                    cand = p.apply(pi)              # all actions of the bundle
                except Exception:
                    log(step, "reject-invalid", p, None)
                    self.buffer.reject([p])
                    continue
                ok, report = self.validator.validate(cand, train[:20])
                if not ok:
                    log(step, "reject-invalid", p, None)
                    self.buffer.reject([p])
                    continue
                try:
                    self._assert_graph_specs(cand)
                except RuntimeError:
                    log(step, "reject-invalid", p, None)
                    self.buffer.reject([p])
                    continue
                gr = self.gate.consider(pi, cand)      # val scores before and after
                metadata_only = all(getattr(e, "kind", "") == "metadata" for e in p.edits)
                if metadata_only:                       # predictions unchanged
                    accept = True
                else:
                    # accepted when the train score does not drop; edits that change no train case also pass
                    tr0 = self.ev.score(self.ev.evaluate(pi, train))
                    tr1 = self.ev.score(self.ev.evaluate(cand, train))
                    accept = tr1 >= tr0 - 1e-9
                    if self.spec.val_metric == "auroc":
                        # train terminal-edge AUROC replaces train balanced accuracy
                        a0 = self.gate.edge_auroc(pi, train)
                        a1 = self.gate.edge_auroc(cand, train)
                        accept = a1 >= a0 - 1e-9
                if accept:
                    pi = cand
                    log(step, "accept", p, gr)
                    self._assert_graph_specs(pi)
                    if gr.val_after > best_val:
                        best_val, improved = gr.val_after, True
                    ship_q.push(gr.val_after, pi,
                                self.registry.archive, step)
                    self._diag.append({"i": len(self._diag), "step": step,
                                       "val": round(gr.val_after, 4),
                                       "edit": p.describe(), "hypothesis": p.hypothesis,
                                       "wins": gr.wins, "losses": gr.losses})
                    if verbose:
                        print(f"[{step:02d}] accept  {p.describe()}  "
                              f"val→{gr.val_after:.3f}  (+{gr.wins}/-{gr.losses})")
                else:
                    log(step, "reject", p, gr)
                    self.buffer.reject([p])

            self._release_idle(pi, train, val)

            if self.on_val:                            # one point per round
                try:
                    ledger_rows = self.ledger.rows()
                    accepted_tail = [r for r in ledger_rows if r.get("action") == "accept"][-3:]
                    proposal_tail = [r for r in ledger_rows
                                     if r.get("action") in {"accept", "reject", "reject-invalid"}][-3:]
                    self.on_val(step, self.gate.score(pi), pi.to_dict(), accepted_tail, proposal_tail)
                except Exception:
                    self.on_val = None                 # a failed callback is switched off
            patience = 0 if improved else patience + 1
            self._save_ckpt(pi, ship_q, step, best_val, patience)
            if verbose and not improved:
                print(f"[{step:02d}] no best-val gain   val={best_val:.3f}  "
                      f"(patience {patience}/{self.spec.patience})")
            if patience >= self.spec.patience:
                break

        p0v = self.ev.score(self.ev.evaluate(self.pi0, self.splits.val))
        hist = {"pi0_val": round(p0v, 4), "trace": self._diag}
        (self._run_dir / "edit_history.json").write_text(json.dumps(hist))
        self.splits.unlock_sealed()
        (self._run_dir / "ship_queue.json").write_text(json.dumps(
            {"best_val": ship_q.best, "k": ship_q.k, "margin": ship_q.margin, "entries": ship_q.to_list(),
             "pi1": ship_q.pi1}))

        def val_cases(entry):
            """Validation cases with the features the entry depends on."""
            reg = FeatureRegistry()
            for raw in (entry.get("specs") or {}).values():
                reg.add(FeatureSpec(**raw))
            reg.inject(val)
            return val

        chosen = select_delivery(ship_q, self.ev, val_case_factory=val_cases)[1] or {}
        pi_final = DecisionGraph.from_dict(chosen["pi"]) if chosen.get("pi") else self.pi0.copy()
        ship_specs = chosen.get("specs", {})
        # inject the features the delivered graph depends on into every split
        deliv = [FeatureSpec(**d) for d in ship_specs.values()]
        delivery_archive = {spec.name: spec for spec in deliv}
        missing = missing_graph_features(pi_final, delivery_archive, self._base_features)
        if missing:
            raise RuntimeError(
                "delivery graph is missing FeatureSpecs for: " + ", ".join(sorted(missing))
            )
        reg = FeatureRegistry()
        for sp in deliv:
            reg.add(sp)
        for cs in (self.splits.train, self.splits.val, self.splits.sealed):
            reg.inject(cs)
        metrics = {
            "pi0_val": val_of(self.pi0),
            "pi_val": self.ev.score(self.ev.evaluate(pi_final, self.splits.val)),
            "ship_specs": [sp.to_dict() for sp in deliv],
        }
        return pi_final, metrics
