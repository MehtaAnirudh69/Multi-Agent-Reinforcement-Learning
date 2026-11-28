"""Multi-agent PPO with a shared actor and a centralized critic.

Training objective, for advantage ``A`` and probability ratio ``r``:

    L = -E[min(r A, clip(r, 1-eps, 1+eps) A)]
        + c_v E[(V - R)^2]
        - c_e E[entropy]

``A`` and ``R`` come from GAE on each agent's own environment reward.
The centralized critic predicts one value per agent from the global state.
Advantages are normalized inside the rollout. The environment reward
definition is not changed; ``reward_scale`` is applied only before GAE.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment.grid_world import N_ACTIONS
from estimation.base_estimator import StateEstimator
from marl.action_mask import local_action_mask
from marl.actor import Actor
from marl.critic import Critic
from marl.rollout_buffer import compute_gae


@dataclass
class MAPPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    entropy_coef_final: float = 0.001
    value_coef: float = 0.5
    epochs: int = 3
    rollout_length: int = 160
    updates: int = 30
    minibatch_size: int = 256
    hidden_size: int = 64
    reward_scale: float = 0.01
    max_grad_norm: float = 0.5


class MAPPO:
    def __init__(self, actor: Actor, critic: Critic, config: MAPPOConfig, seed: int) -> None:
        self.actor = actor
        self.critic = critic
        self.config = config
        self.optimizer = torch.optim.Adam(
            list(actor.parameters()) + list(critic.parameters()),
            lr=config.learning_rate,
        )
        self.generator = torch.Generator().manual_seed(seed)

    def update(
        self,
        features: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        critic_states: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> dict[str, float]:
        steps, n_agents, feature_dim = features.shape
        flat_features = features.reshape(-1, feature_dim)
        flat_actions = actions.reshape(-1)
        flat_old = old_log_probs.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        centered = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)
        agent_index = torch.arange(n_agents, device=features.device).view(1, n_agents).expand(steps, n_agents)
        agent_index = agent_index.reshape(-1)
        flat_states = critic_states.unsqueeze(1).expand(steps, n_agents, critic_states.shape[-1])
        flat_states = flat_states.reshape(steps * n_agents, critic_states.shape[-1])
        if masks is None:
            flat_masks = None
        else:
            flat_masks = masks.reshape(steps * n_agents, masks.shape[-1])
        config = self.config
        totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        passes = 0
        count = flat_features.shape[0]
        for _ in range(config.epochs):
            permutation = torch.randperm(count, generator=self.generator)
            for start in range(0, count, config.minibatch_size):
                index = permutation[start : start + config.minibatch_size]
                batch_mask = None if flat_masks is None else flat_masks[index]
                dist = self.actor.distribution(flat_features[index], batch_mask)
                log_prob = dist.log_prob(flat_actions[index])
                entropy = dist.entropy().mean()
                ratio = torch.exp(log_prob - flat_old[index])
                unclipped = ratio * centered[index]
                clipped = (
                    torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * centered[index]
                )
                policy_loss = -torch.min(unclipped, clipped).mean()
                predicted = self.critic(flat_states[index])
                chosen = predicted.gather(1, agent_index[index].unsqueeze(1)).squeeze(1)
                value_loss = config.value_coef * nn.functional.mse_loss(chosen, flat_returns[index])
                loss = policy_loss + value_loss - config.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    config.max_grad_norm,
                )
                self.optimizer.step()
                totals["policy"] += float(policy_loss.item())
                totals["value"] += float(value_loss.item())
                totals["entropy"] += float(entropy.item())
                passes += 1
        return {key: value / max(passes, 1) for key, value in totals.items()}


def select_actions(
    actor: Actor,
    estimator: StateEstimator,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    deterministic: bool,
    grid_size: int,
    radius: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return actions, log-probabilities, latent features and the legal-action mask.

    The mask is built from ``observations`` after dropout. It is applied
    before sampling and before the greedy choice, and the stored
    log-probability is the masked one so the PPO ratio stays valid.
    """
    # Estimators were fit with actions in 0..4. A reset uses -1 so the actor
    # one-hot can mean "no previous action"; the estimator still sees stay.
    estimator_actions = np.clip(np.asarray(previous_actions, dtype=np.int64), 0, N_ACTIONS - 1)
    features = _with_previous_action(
        estimator.transform(observations, estimator_actions),
        previous_actions,
    )
    mask = local_action_mask(observations, grid_size, radius)
    with torch.no_grad():
        action, log_prob, _ = actor.act(
            torch.as_tensor(features, dtype=torch.float32),
            deterministic,
            torch.as_tensor(mask),
        )
    return (
        action.numpy().astype(np.int64),
        log_prob.numpy().astype(np.float32),
        features,
        mask,
    )


def _with_previous_action(features: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
    """Append a one-hot of the action this agent took last step.

    A memoryless greedy policy on a grid can cycle between two cells.
    The previous action is the agent's own, not another agent's observation
    and not the global map. An invalid or reset index leaves the one-hot at 0.
    """
    features = np.asarray(features, dtype=np.float32)
    previous = np.asarray(previous_actions, dtype=np.int64).reshape(-1)
    one_hot = np.zeros((features.shape[0], N_ACTIONS), dtype=np.float32)
    valid = (previous >= 0) & (previous < N_ACTIONS)
    rows = np.flatnonzero(valid)
    one_hot[rows, previous[rows]] = 1.0
    return np.concatenate([features, one_hot], axis=1)


def save_mappo(path: Path, actor: Actor, critic: Critic, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_actor(path: Path) -> tuple[Actor, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    actor = Actor(int(metadata["input_dim"]), hidden=int(metadata["hidden_size"]))
    actor.load_state_dict(payload["actor"])
    actor.eval()
    return actor, metadata
