"""Input bundle (Ctx) and output envelope (ExpertReturn) of an expert, and the parsers for an LLM reply."""
from __future__ import annotations

from dataclasses import dataclass, field

from harness.method.features import FeatureSpec
from harness.method.proposer import Proposal, _EDIT_TYPES, _build_edit


ORDER = ["heuristic", "feature", "tool", "diagnose", "regularizer"]


_WARMUP = 10          # number of first steps without the feature expert


# Categories whose features are 0/1 or count indicators; lab, vital, infusion and demographic carry values.
# Names are "<category>: <name>" or "<category>_<name>".
_CTX_CATEGORIES = frozenset({
    "diagnosis", "medication", "procedure", "drg", "care",        # MIMIC
    "condition", "drug", "observation", "visit",                  # EHRSHOT
})


def _category(name) -> str:
    """Text before the first ":" or "_" of a feature name."""
    s = str(name)
    cuts = [i for i in (s.find(":"), s.find("_")) if i > 0]
    return s[:min(cuts)] if cuts else s


def is_context_feature(name) -> bool:
    return _category(name) in _CTX_CATEGORIES


@dataclass
class Ctx:
    graph: object
    decisions: set
    streams: list
    feature_names: list
    wrong: list
    train_results: list
    train: list
    snapshot_str: str
    examples: str
    ev: object
    model: str | None = None
    seed: int = 0
    broker: object = None            # FeatureBroker; None = recall disabled
    datapack: dict = None            # output of build_datapack
    pool: dict = None                # output of resolve_requests from the previous round
    feature_budget: int = 0          # cap on active created features, 0 = no cap
    created_n: int = 0               # active created features, external ones excluded
    craft_cap: int = 0               # new features per round over all experts, 0 = no cap
    capabilities: dict = None        # data-source availability of this database
    topology_guidance: bool = False  # show graph.topology_idea in the prompts
    purify_edge: dict = None         # edge the tool expert must address on a purification step
    gate: object = None              # Gate; its metric ranks candidate splits
    task_brief: str = ""             # task line at the top of each prompt, may be ""
    titles: dict = None              # feature_name -> concept name, for names that are codes


@dataclass
class ExpertReturn:
    name: str
    narration: str = ""
    proposals: list = field(default_factory=list)
    features: list = field(default_factory=list)
    fits: list = field(default_factory=list)
    requests: list = field(default_factory=list)   # for the next round: [{kind, target, rationale, extra}]
    questions: list = field(default_factory=list)  # multimodal evidence questions
    convo: list = field(default_factory=list)
    system_prompt: str = ""                       # set by the multimodal experts


def _display_features(feats):
    return {k: v for k, v in feats.items()
            if not (is_context_feature(k) and (v or 0) < 1)}


def _parse_raw(data, decisions):
    props = []
    for p in data.get("proposals", []) or []:
        hyp = (p.get("hypothesis") or "").strip()
        edits = [e for e in (p.get("edits") or [])
                 if isinstance(e, dict) and e.get("type") in _EDIT_TYPES]
        if not hyp or hyp == "(none)" or not edits:
            continue
        props.append({"hypothesis": hyp, "edits": edits, "explanation": p.get("explanation", "")})
    feats = []
    for ff in data.get("features", []) or []:
        try:
            spec = FeatureSpec(name=str(ff["name"]), kind=ff.get("kind", "expr"),
                               hypothesis=ff.get("hypothesis", ""), explanation=ff.get("explanation", ""),
                               expr=ff.get("expr", ""), op=ff.get("op", ""), stream=ff.get("stream", ""),
                               window_h=float(ff.get("window_h", 0) or 0))
        except Exception:
            continue
        if spec.name and spec.valid() and spec.hypothesis.strip():
            feats.append(spec)
    fits = []
    for fr in data.get("fits", []) or []:
        f, d = fr.get("features"), fr.get("decision")
        if isinstance(f, list) and f and d in decisions:
            fits.append({"features": [str(x) for x in f], "decision": d,
                         "concept": fr.get("concept")})
    return props, feats, fits


def _parse_requests(data):
    out = []
    for r in data.get("requests", []) or []:
        k = r.get("kind")
        if k in ("recall", "cart", "score", "diagnostic") and r.get("target") not in (None, ""):
            out.append({"kind": k, "target": r.get("target"), "rationale": r.get("rationale", ""),
                        "extra": {kk: vv for kk, vv in r.items() if kk not in ("kind", "target", "rationale")}})
    return out[:6]


def _build_proposal(item, decisions):
    if item.get("built") is not None:
        return item["built"]
    edits = [ed for ed in (_build_edit(e, decisions) for e in item["edits"]) if ed is not None]
    if not edits:
        return None
    return Proposal(edits, item["hypothesis"], item.get("explanation", ""), item["source"], "group")
