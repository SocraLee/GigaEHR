"""Settings of one graph search: task description, label and feature lists, search controls."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunSpec:
    name: str
    decision_task: str                       # task description, first line of every expert prompt
    decisions: list[str] = field(default_factory=list)        # allowed decision labels
    feature_schema: list[str] = field(default_factory=list)   # features the graph may read
    history_streams: list[str] = field(default_factory=list)  # event streams available for new features
    data_capabilities: dict = field(default_factory=dict)     # data domains of the site, shown to the experts

    # search controls
    max_steps: int = 40
    patience: int = 6                       # steps without a validation gain before stopping
    model: str = ""                         # "" = llm.DEFAULT_MODEL
    feature_budget: int = 0                 # max active created features; 0 = no cap
    craft_cap: int = 0                      # max new features per step; 0 = no cap
    prune_unused_features: bool = False     # drop created features the graph does not read, at the end of each step
    allow_abstain: bool = False             # allow tentative "lean <class>" leaves, scored as that class
    topology_guidance: bool = False  # keep a graph-level design note and show it to the experts
    val_metric: str = "auroc"        # "auroc" (macro one-vs-rest if multiclass) | "bacc"
    purify_edges: bool = False       # from step `purify_at`, split one impure decision edge per step
    purify_at: int = 0               # first purification step; 0 = last 10 steps
    purify_max: int = 5              # max edges to purify
    purify_method: str = "cart"      # "cart" | "l1" | "scorecard"

    def brief(self) -> str:
        """Task line for the expert prompts."""
        return task_brief(self.decision_task)

    def validate(self) -> None:
        if not self.name or not self.decision_task:
            raise ValueError("run_spec needs a name and a decision_task")
        if not self.decisions:
            raise ValueError("run_spec.decisions must list the closed action space")
        if not self.feature_schema:
            raise ValueError("run_spec.feature_schema must list the attributes π may read")

    @staticmethod
    def from_dict(d: dict) -> "RunSpec":
        known = set(RunSpec.__dataclass_fields__)
        return RunSpec(**{k: v for k, v in d.items() if k in known})


def task_brief(decision_task: str) -> str:
    """Task line put at the top of every expert prompt; "" if decision_task is empty."""
    if not (decision_task or "").strip():
        return ""
    return f"TASK: {decision_task.strip()}\n\n"
