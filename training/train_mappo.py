"""Train one MAPPO policy on top of a frozen estimator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from environment import GridWorld
from environment.grid_world import N_ACTIONS
from estimation.base_estimator import StateEstimator
from marl.actor import Actor
from marl.critic import Critic
from marl.mappo import MAPPO, MAPPOConfig, save_mappo, select_actions
from marl.rollout_buffer import compute_gae


def train_mappo(
    estimator: StateEstimator,
    observation_loss: float,
    seed: int,
    config: MAPPOConfig,
    checkpoint: Path,
    method: str,
) -> list[dict[str, float]]:
    """Update actor and critic. ``estimator`` is not optimized."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = GridWorld.from_yaml()
    env.config = replace(env.config, max_steps=80)
    env.set_observation_loss(observation_loss)
    observations, _ = env.reset(seed=seed)
    estimator.reset(env.config.n_agents)
    actor = Actor(estimator.latent_dim + N_ACTIONS, hidden=config.hidden_size)
    n_agents = env.config.n_agents
    critic = Critic(env.get_global_feature_vector().shape[0], n_agents=n_agents, hidden=config.hidden_size)
    algorithm = MAPPO(actor, critic, config, seed)
    previous = np.full(env.config.n_agents, -1, dtype=np.int64)
    curve: list[dict[str, float]] = []

    start_entropy = config.entropy_coef
    end_entropy = config.entropy_coef_final
    for update in range(config.updates):
        fraction = update / max(config.updates - 1, 1)
        algorithm.config.entropy_coef = start_entropy + (end_entropy - start_entropy) * fraction
        actor.eval()
        critic.eval()
        features, actions, log_probs, masks = [], [], [], []
        values, rewards, dones, states = [], [], [], []
        episode_return = 0.0
        episode_length = 0
        completed: list[tuple[float, int, float]] = []
        for _ in range(config.rollout_length):
            observation_matrix = np.stack([item.flat for item in observations])
            action, log_prob, feature, mask = select_actions(
                actor,
                estimator,
                observation_matrix,
                previous,
                deterministic=False,
                grid_size=env.config.grid_size,
                radius=env.config.visibility_radius,
            )
            state = env.get_global_feature_vector()
            with torch.no_grad():
                value = critic(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            observations, reward_vector, done, info = env.step(action.tolist())
            episode_return += float(np.sum(reward_vector))
            episode_length += 1
            features.append(feature)
            actions.append(action)
            log_probs.append(log_prob)
            masks.append(mask)
            values.append(value)
            rewards.append(np.asarray(reward_vector, dtype=np.float32) * config.reward_scale)
            dones.append(1.0 if done else 0.0)
            states.append(state)
            previous = action
            if done:
                completed.append((episode_return, episode_length, 1.0 if info["success"] else 0.0))
                episode_return = 0.0
                episode_length = 0
                estimator.reset(env.config.n_agents)
                observations, _ = env.reset()
                previous = np.full(env.config.n_agents, -1, dtype=np.int64)
        if dones[-1] == 1.0:
            bootstrap = np.zeros(n_agents, dtype=np.float32)
        else:
            with torch.no_grad():
                bootstrap = (
                    critic(torch.as_tensor(env.get_global_feature_vector(), dtype=torch.float32).unsqueeze(0))
                    .squeeze(0)
                    .numpy()
                )
        advantages, returns = compute_gae(
            np.asarray(rewards, dtype=np.float32),
            np.asarray(values, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            bootstrap,
            config.gamma,
            config.gae_lambda,
        )
        actor.train()
        critic.train()
        metrics = algorithm.update(
            torch.as_tensor(np.stack(features), dtype=torch.float32),
            torch.as_tensor(np.stack(actions), dtype=torch.long),
            torch.as_tensor(np.stack(log_probs), dtype=torch.float32),
            torch.as_tensor(advantages, dtype=torch.float32),
            torch.as_tensor(returns, dtype=torch.float32),
            torch.as_tensor(np.stack(states), dtype=torch.float32),
            torch.as_tensor(np.stack(masks)),
        )
        mean_return = float(np.mean([item[0] for item in completed])) if completed else float("nan")
        success = float(np.mean([item[2] for item in completed])) if completed else float("nan")
        curve.append(
            {
                "update": float(update),
                "method": method,
                "observation_loss": observation_loss,
                "seed": float(seed),
                "mean_episode_return": mean_return,
                "success_rate": success,
                "policy_loss": metrics["policy"],
                "value_loss": metrics["value"],
                "entropy": metrics["entropy"],
            }
        )
        actor.eval()
        critic.eval()

    save_mappo(
        checkpoint,
        actor,
        critic,
        {
            "input_dim": estimator.latent_dim + N_ACTIONS,
            "hidden_size": config.hidden_size,
            "method": method,
            "observation_loss": observation_loss,
            "seed": seed,
            "global_dim": int(env.get_global_feature_vector().shape[0]),
        },
    )
    return curve
