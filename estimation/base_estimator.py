"""Shared operations for a frozen state estimator used by an actor.

An estimator maps the agent's own observation, and optionally its action
history, to a vector. It must not read ``GlobalState`` while the actor is
choosing an action. Training code may use the global state only as a
supervised label.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class StateEstimator:
    """Online encoder used during a rollout.

    ``transform`` receives the current dropped observations of every agent,
    shape ``(n_agents, obs_dim)``, and the previous joint action. It returns
    a float32 array of shape ``(n_agents, latent_dim)``.
    """

    name = "base"
    latent_dim = 0

    def reset(self, n_agents: int) -> None:
        """Clear recurrent state at an episode boundary."""

    def transform(self, observations: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path, **kwargs: object) -> StateEstimator:
        raise NotImplementedError
