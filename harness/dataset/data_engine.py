"""The ``Dataset`` container shared by all methods, and its loader ``build_dataset(cfg)``."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.utils.types import Case          # noqa: E402

CACHE = ROOT / "experiments" / "cache"


@dataclass
class _Splits:
    """Case lists per split; reading ``sealed`` raises until ``unlock_sealed()`` is called."""
    train: list
    val: list
    _sealed: list
    _unlocked: bool = False

    def unlock_sealed(self):
        self._unlocked = True

    @property
    def sealed(self):
        if not self._unlocked:
            raise RuntimeError("sealed accessed during search — firewall violation")
        return self._sealed


@dataclass
class Dataset:
    cases: dict            # "train" / "val" / "sealed" -> list[Case]
    gate_val: list         # validation cases used by the search
    features: list         # base scalars + event names observed in train
    decisions: list
    cohort_hash: str
    split_hash: str
    manifest: dict
    history_streams: list = field(default_factory=list)   # event streams available for feature creation
    universe: dict | None = None                  # case_id -> {stream: [(hours before t0, value)]}, all streams
    program_features: list | None = None           # features a graph can read: base scalars + promoted streams
    presence_features: set[str] = field(default_factory=set)  # streams whose absence is 0 when promoted

    def as_gate_splits(self) -> _Splits:
        """View used by the search, with ``gate_val`` as validation."""
        return _Splits(self.cases["train"], self.gate_val, self.cases["sealed"])

    def _universe_for(self, case_id):
        universe = self.universe or {}
        per = universe.get(case_id)
        if per is None:
            try:
                per = universe.get(int(case_id))
            except (TypeError, ValueError):
                per = None
        if per is None:
            per = universe.get(str(case_id))
        return per or {}

    def materialize_view(self, promoted_features=()) -> "Dataset":
        """Copy of the dataset with the value closest to t0 of each promoted stream added as a scalar feature.

        Event lists and the universe are shared with the original, not copied.
        """
        promoted = list(dict.fromkeys(promoted_features or ()))
        cases = {}
        for split, source_cases in self.cases.items():
            built = []
            for case in source_cases:
                features = dict(case.features)
                history = dict(case.history or {})
                per = self._universe_for(case.id)
                for name in promoted:
                    points = per.get(name) or history.get(name) or []
                    if points:
                        # offsets are hours before t0: the smallest is the latest event
                        features[name] = float(min(points, key=lambda p: p[0])[1])
                    elif name in self.presence_features:
                        features[name] = 0.0
                built.append(Case(case.id, features, case.label, history))
            cases[split] = built
        base = list(self.program_features if self.program_features is not None else self.features)
        schema = list(dict.fromkeys(base + promoted))
        manifest = dict(self.manifest)
        manifest["core_features"] = promoted
        return Dataset(
            cases=cases,
            gate_val=cases["val"],
            features=self.features,
            decisions=self.decisions,
            cohort_hash=self.cohort_hash,
            split_hash=self.split_hash,
            manifest=manifest,
            history_streams=list(self.history_streams),
            universe=self.universe,
            program_features=schema,
            presence_features=set(self.presence_features),
        )

    def attach_spec_streams(self, specs) -> None:
        """Add the raw streams the given FeatureSpecs read to each case's history, in place."""
        streams = {getattr(spec, "stream", "") for spec in specs if getattr(spec, "stream", "")}
        if not streams:
            return
        for split_cases in self.cases.values():
            for case in split_cases:
                per = self._universe_for(case.id)
                for name in streams:
                    if name not in case.history and per.get(name):
                        case.history[name] = list(per[name])


def build_dataset(cfg, *, recall_pool_fn=None) -> Dataset:
    """Load the dataset in ``cfg.cohort.dataset_dir`` (written by a builder in ``data_adaptors``)."""
    from harness.dataset.loader import load_dataset
    if not cfg.cohort.dataset_dir:
        raise ValueError(f"{cfg.name}: cohort.dataset_dir is empty; build the dataset with a harness.dataset.data_adaptors builder first")
    return load_dataset(cfg.cohort.dataset_dir, decisions=cfg.cohort.decisions, cfg=cfg,
                        recall_pool_fn=recall_pool_fn)
