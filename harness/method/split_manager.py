"""Train/val/sealed split; `sealed` raises until `unlock_sealed` is called."""
from __future__ import annotations

import random

from harness.utils.types import Case


class SplitManager:
    def __init__(self, cases: list[Case], *, val_frac: float = 0.25,
                 sealed_frac: float = 0.25, seed: int = 42) -> None:
        rng = random.Random(seed)
        shuffled = cases[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_sealed = int(n * sealed_frac)
        n_val = int(n * val_frac)
        self._sealed = shuffled[:n_sealed]
        self.val = shuffled[n_sealed:n_sealed + n_val]
        self.train = shuffled[n_sealed + n_val:]
        self._sealed_unlocked = False

    def unlock_sealed(self) -> None:
        """Call once, for the final evaluation."""
        self._sealed_unlocked = True

    @property
    def sealed(self) -> list[Case]:
        if not self._sealed_unlocked:
            raise RuntimeError(
                "sealed test set accessed during search — firewall violation. "
                "Call unlock_sealed() only for the final one-shot evaluation."
            )
        return self._sealed
