"""On-policy storage for one MAPPO rollout.

Each agent keeps its own scaled reward. The environment reward definition
is unchanged; ``reward_scale`` is applied by the trainer before GAE.
Logged episode returns use the original environment rewards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Rollout:
    features: torch.Tensor  # (T, n_agents, latent)
    actions: torch.Tensor  # (T, n_agents)
    log_probs: torch.Tensor  # (T, n_agents)
    values: torch.Tensor  # (T,)
    rewards: torch.Tensor  # (T,) scaled team reward
    dones: torch.Tensor  # (T,)
    advantages: torch.Tensor  # (T,)
    returns: torch.Tensor  # (T,)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    bootstrap: float | np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation.

    ``rewards`` and ``values`` may be ``(T,)`` or ``(T, n_agents)``. A 2-D
    input gives each agent its own advantage from its own reward. ``dones[t]``
    is 1 when the transition at ``t`` ended the episode, so the next state's
    value must not leak into the previous episode.
    """
    reward_matrix = np.asarray(rewards, dtype=np.float32)
    value_matrix = np.asarray(values, dtype=np.float32)
    done_vector = np.asarray(dones, dtype=np.float32)
    squeeze = reward_matrix.ndim == 1
    if squeeze:
        reward_matrix = reward_matrix[:, None]
        value_matrix = value_matrix[:, None]
    bootstrap_vector = np.asarray(bootstrap, dtype=np.float32).reshape(1, -1)
    if bootstrap_vector.shape[1] == 1 and reward_matrix.shape[1] > 1:
        bootstrap_vector = np.repeat(bootstrap_vector, reward_matrix.shape[1], axis=1)
    advantages = np.zeros_like(reward_matrix)
    next_value = bootstrap_vector.reshape(-1)
    next_advantage = np.zeros(reward_matrix.shape[1], dtype=np.float32)
    for time in range(reward_matrix.shape[0] - 1, -1, -1):
        mask = 1.0 - float(done_vector[time])
        delta = reward_matrix[time] + gamma * next_value * mask - value_matrix[time]
        next_advantage = delta + gamma * gae_lambda * mask * next_advantage
        advantages[time] = next_advantage
        next_value = value_matrix[time]
    returns = advantages + value_matrix
    if squeeze:
        return advantages[:, 0], returns[:, 0]
    return advantages, returns
