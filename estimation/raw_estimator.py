"""Identity encoder used by the raw-observation MAPPO run.

The actor receives the dropped local vector directly. ``latent_dim`` is then
the observation dimension, which the results table reports as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from estimation.base_estimator import StateEstimator


class RawEstimator(StateEstimator):
    name = "raw"

    def __init__(self, obs_dim: int) -> None:
        self.latent_dim = int(obs_dim)

    def transform(self, observations: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        del previous_actions
        return np.asarray(observations, dtype=np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"raw {self.latent_dim}\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path, **kwargs: object) -> RawEstimator:
        del path, kwargs
        raise RuntimeError("Construct RawEstimator(obs_dim) directly.")
