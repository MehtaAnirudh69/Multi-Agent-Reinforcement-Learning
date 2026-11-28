"""Episode statistics for a fixed controller.

Returns use the environment reward summed across agents and across time.
The team-completion bonus is inside each agent's reward, so the summed
return counts that bonus once per agent. Success is 1 only when every
target was visited before the step limit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from environment import GridWorld
from environment.observations import all_local_observations, apply_observation_loss
from estimation.autoencoder import AutoencoderEstimator
from estimation.base_estimator import StateEstimator
from estimation.gru_estimator import GRUEstimator
from estimation.pca_estimator import PCAEstimator
from marl.actor import Actor
from marl.mappo import select_actions


@dataclass
class EpisodeSummary:
    mean_return: float
    success_rate: float
    mean_length: float
    collision_rate: float
    episodes: int


def _run_episode(env: GridWorld, choose) -> tuple[float, bool, int, int]:
    observations, _ = env.reset() if False else (None, None)
    del observations
    total = 0.0
    collisions = 0
    steps = 0
    done = False
    info: dict = {"success": False}
    previous = np.zeros(env.config.n_agents, dtype=np.int64)
    observations = env.get_all_local_observations()
    while not done:
        actions = choose(observations, previous)
        observations, rewards, done, info = env.step(actions)
        total += float(np.sum(rewards))
        collisions += int(info["obstacle_collisions"]) + int(info["agent_collisions"])
        steps += 1
        previous = np.asarray(actions, dtype=np.int64)
    return total, bool(info["success"]), steps, collisions


def summarize(records: list[tuple[float, bool, int, int]]) -> EpisodeSummary:
    returns = np.asarray([item[0] for item in records], dtype=np.float64)
    successes = np.asarray([item[1] for item in records], dtype=np.float64)
    lengths = np.asarray([item[2] for item in records], dtype=np.float64)
    collisions = np.asarray([item[3] for item in records], dtype=np.float64)
    steps = float(lengths.sum())
    return EpisodeSummary(
        mean_return=float(returns.mean()),
        success_rate=float(successes.mean()),
        mean_length=float(lengths.mean()),
        collision_rate=float(collisions.sum() / steps) if steps else 0.0,
        episodes=len(records),
    )


def evaluate_episodes(env: GridWorld, seeds: list[int], episodes_per_seed: int, choose) -> EpisodeSummary:
    records = []
    for seed in seeds:
        env.reset(seed=int(seed))
        for episode in range(episodes_per_seed):
            if episode > 0:
                env.reset()
            # choose() closes over estimator and must see a fresh episode.
            records.append(_run_episode_from_current(env, choose))
    return summarize(records)


def _run_episode_from_current(env: GridWorld, choose) -> tuple[float, bool, int, int]:
    total = 0.0
    collisions = 0
    steps = 0
    done = False
    info: dict = {"success": False, "obstacle_collisions": 0, "agent_collisions": 0}
    previous = np.full(env.config.n_agents, -1, dtype=np.int64)
    observations = env.get_all_local_observations()
    while not done:
        actions = choose(observations, previous)
        observations, rewards, done, info = env.step(list(map(int, actions)))
        total += float(np.sum(rewards))
        collisions += int(info["obstacle_collisions"]) + int(info["agent_collisions"])
        steps += 1
        previous = np.asarray(actions, dtype=np.int64)
    return total, bool(info["success"]), steps, collisions


def evaluate_mappo(
    env: GridWorld,
    actor: Actor,
    estimator: StateEstimator,
    seeds: list[int],
    episodes_per_seed: int,
) -> EpisodeSummary:
    records = []
    for seed in seeds:
        for episode in range(episodes_per_seed):
            if episode == 0:
                env.reset(seed=int(seed))
            else:
                env.reset()
            estimator.reset(env.config.n_agents)
            records.append(_run_episode_from_current(env, _policy_choose(actor, estimator, env)))
    return summarize(records)


def _policy_choose(actor: Actor, estimator: StateEstimator, env: GridWorld):
    def choose(observations, previous):
        matrix = np.stack([item.flat for item in observations])
        actions, _, _, _ = select_actions(
            actor,
            estimator,
            matrix,
            previous,
            deterministic=True,
            grid_size=env.config.grid_size,
            radius=env.config.visibility_radius,
        )
        return actions

    return choose


def clean_window_error(
    estimator: StateEstimator,
    observation_loss: float,
    seeds: list[int],
    episodes_per_seed: int,
    rng_seed: int = 123,
) -> tuple[float, float]:
    """Mean squared error against the pre-dropout local window, and latency in ms.

    The decoder, when one exists, is applied to the dropped observation.
    The raw encoder has no decoder, so its error is the difference between
    the dropped vector and the clean vector.
    """
    rng = np.random.default_rng(rng_seed)
    squared = []
    durations = []
    for seed in seeds:
        for episode in range(episodes_per_seed):
            env = GridWorld.from_yaml()
            env.set_observation_loss(0.0)
            if episode == 0:
                env.reset(seed=int(seed))
            else:
                env.reset(seed=int(seed) + episode)
            estimator.reset(env.config.n_agents)
            previous = np.zeros(env.config.n_agents, dtype=np.int64)
            done = False
            while not done:
                clean = all_local_observations(env.state, env.config.visibility_radius)
                if observation_loss > 0:
                    dropped = [apply_observation_loss(item, observation_loss, rng) for item in clean]
                else:
                    dropped = clean
                matrix = np.stack([item.flat for item in dropped])
                clean_matrix = np.stack([item.flat for item in clean])
                started = time.perf_counter()
                if isinstance(estimator, PCAEstimator):
                    restored = estimator.reconstruct(matrix)
                elif isinstance(estimator, AutoencoderEstimator):
                    restored = estimator.reconstruct(matrix)
                elif isinstance(estimator, GRUEstimator):
                    estimator.transform(matrix, previous)
                    restored = estimator._last_decoded
                else:
                    restored = matrix
                durations.append((time.perf_counter() - started) * 1000.0)
                squared.append(float(np.mean((restored - clean_matrix) ** 2)))
                actions = rng.integers(0, 5, size=env.config.n_agents)
                _, _, done, _ = env.step(actions.tolist())
                previous = actions
    return float(np.mean(squared)), float(np.mean(durations))
