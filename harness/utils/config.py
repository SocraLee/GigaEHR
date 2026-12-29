"""Experiment config, loaded from YAML.

Two runs are comparable only if their (cohort_hash, split_hash) match.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import yaml

@dataclass
class CohortConfig:
    disease: str
    meds_db: str = ""
    raw_mimic: str = ""
    year_exclude_bucket: str = ""     # anchor_year_group to drop when year_include is empty
    dataset_dir: str = ""             # folder with cases.parquet and features.parquet
    year_include: list = field(default_factory=list)  # anchor_year_groups to keep; [] = all except year_exclude_bucket
    decisions: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    context_top_n: int = 40           # candidate features kept per recall strategy
    context_min_support: int = 0      # min cases with a value for a candidate feature
    raw_pool: bool = False            # rank all event features of the dataset with recall_strategies
    obs_window_h: int = 0             # observations up to t0 + obs_window_h are visible, actions only before t0
    recall_strategies: list = field(default_factory=lambda: ["stat", "llm"])  # "stat" | "xgboost" | "l1" | "llm"
    label_window_h: int = 6           # outcome or index window, task-specific
    index_def: str = ""
    label_def: str = ""
    data_capabilities: dict = field(default_factory=dict)  # data domains of the site, shown to the experts
    recall_prompt_addendum: str = ""  # extra paragraph for the LLM recall prompt
    # LLM recall name matching: "tfidf" (char n-gram cosine) | "legacy" (word overlap)
    llm_recall_match: str = "tfidf"


@dataclass
class SplitConfig:
    # built datasets: "random" draws a new split, any other value keeps the stored one
    # dataset builders: "predefined" (sealed = the database's held_out split) | "uniform" | "random"
    kind: str = "predefined"
    seed: int = 42
    val_frac: float = 0.15            # both fractions are used only for "random"
    sealed_frac: float = 0.15


_SEARCH_CHOICES = {
    "variant": ("standard", "no-rules", "from-scratch"),
    "val_metric": ("auroc", "bacc"),
    "purify_method": ("cart", "l1", "scorecard"),
}


@dataclass
class SearchConfig:
    max_steps: int = 14
    patience: int = 6           # steps without a validation gain before stopping
    variant: str = "standard"   # standard | no-rules (same as standard) | from-scratch (no guideline graph)
    feature_budget: int = 0     # max active created features; 0 = no cap
    craft_cap: int = 0          # max new features per step; 0 = no cap
    prune_unused_features: bool = False  # drop created features the graph does not read after each step
    allow_abstain: bool = False # allow tentative "lean <class>" leaves, scored as that class
    beam: int = 1               # independent runs; the final graph is chosen on validation
    # if validation would pick the initial graph although edits were accepted, choose among the
    # first accepted graph of each beam instead
    pi1_floor: bool = False
    topology_guidance: bool = False  # keep a graph-level design note; off in the last beam when beam > 1
    # gate metric: "auroc" (terminal-edge purity, macro one-vs-rest if multiclass) | "bacc"
    val_metric: str = "auroc"
    purify_edges: bool = False  # from step `purify_at`, split one impure decision edge per step
    purify_at: int = 0          # first purification step; 0 = last 10 steps
    purify_max: int = 5         # max edges to purify
    # "cart" (shallow tree) | "l1" (linear score), both fitted on the train cases of the edge;
    # "scorecard" = proposed by the tool expert
    purify_method: str = "cart"

    def __post_init__(self):
        for key, allowed in _SEARCH_CHOICES.items():
            if getattr(self, key) not in allowed:
                raise ValueError(f"search.{key}: {getattr(self, key)!r} is not one of {list(allowed)}")


@dataclass
class ModalityProviderConfig:
    """One modality backend with its schedule and feature budget."""

    id: str = ""
    backend: str = "prism2"             # prism2 (slide question answering)
    enabled: bool = True
    capabilities: str = ""
    service_url: str = ""                # HTTP endpoint of the PRISM2 service
    dataset_id: str = ""                 # dataset name on the server
    delivery_token_env: str = ""         # environment variable that holds the token
    start_step: int = 10                 # first search step with a request
    request_every: int = 10              # steps between requests
    result_lag: int = 5                  # steps from a request to its features
    questions_per_batch: int = 2
    total_budget: int = 10
    request_timeout_s: float = 30.0
    job_timeout_s: float = 3600.0


@dataclass
class MultimodalConfig:
    """Features requested from extra modalities during the search; each provider has its own schedule."""
    enabled: bool = False             # in YAML, true by default when providers are listed; false switches all off
    providers: list[ModalityProviderConfig] = field(default_factory=list)

    @property
    def active(self) -> list[ModalityProviderConfig]:
        """The providers that run."""
        return [p for p in self.providers if self.enabled and p.enabled]


@dataclass
class ExperimentConfig:
    name: str
    cohort: CohortConfig
    split: SplitConfig
    methods: list[str]
    guideline_version: str = ""
    guideline_path: str = ""
    model: str = ""                   # "" = llm.DEFAULT_MODEL
    search: SearchConfig = field(default_factory=SearchConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)

    @staticmethod
    def _h(obj) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

    def cohort_hash(self) -> str:
        """16-character hash of the cohort definition; the prompt-only fields are left out."""
        cohort = asdict(self.cohort)
        for key in ("data_capabilities", "recall_prompt_addendum", "llm_recall_match"):
            cohort.pop(key)
        return self._h(cohort)[:16]

    def config_hash(self) -> str:
        """16-character hash of everything that can change a run: cohort, split, guideline version, model,
        search settings and multimodal providers."""
        return self._h({"cohort": asdict(self.cohort), "split": asdict(self.split),
                        "guideline": self.guideline_version, "model": self.model,
                        "search": asdict(self.search), "multimodal": asdict(self.multimodal)})[:16]


def _known(section: str, raw: dict, allowed) -> dict:
    """raw, or {} for None; raises on a key that is not in `allowed`."""
    unknown = sorted(set(raw or {}) - set(allowed))
    if unknown:
        raise ValueError(f"unknown config keys in {section}: {', '.join(unknown)}")
    return dict(raw or {})


def load_config(path: str) -> ExperimentConfig:
    d = _known(path, yaml.safe_load(open(path)),
               ("name", "cohort", "split", "methods", "guideline", "model", "search", "multimodal"))
    guideline = _known("guideline", d.get("guideline"), ("version", "path"))
    multimodal_raw = _known("multimodal", d.get("multimodal"), MultimodalConfig.__dataclass_fields__)
    providers = [ModalityProviderConfig(**_known("multimodal.providers", item, ModalityProviderConfig.__dataclass_fields__))
                 for item in multimodal_raw.get("providers") or []]
    multimodal = MultimodalConfig(enabled=multimodal_raw.get("enabled", bool(providers)), providers=providers)
    if multimodal.enabled and not providers:
        raise ValueError("multimodal.enabled needs at least one entry in multimodal.providers")
    return ExperimentConfig(
        name=d["name"],
        cohort=CohortConfig(**_known("cohort", d["cohort"], CohortConfig.__dataclass_fields__)),
        split=SplitConfig(**_known("split", d.get("split"), SplitConfig.__dataclass_fields__)),
        methods=d["methods"],
        guideline_version=guideline.get("version", ""),
        guideline_path=guideline.get("path", ""),
        model=d.get("model", ""),         # "" = llm.DEFAULT_MODEL
        search=SearchConfig(**_known("search", d.get("search"), SearchConfig.__dataclass_fields__)),
        multimodal=multimodal,
    )
