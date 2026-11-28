"""Cooperative reward.

The environment, not a policy or an external model, computes every reward.

Each term has a specific job:

* ``target_reached`` pays an agent for occupying a target that was still open.
* ``progress_per_cell`` pays movement that reduces Manhattan distance to the
  nearest open target, and charges the same amount per cell when that
  distance grows. A one-sided bonus can be farmed by stepping forward and
  back. The symmetric term cancels that cycle, and the timestep penalty
  then makes the cycle strictly negative.
* ``obstacle_collision`` and ``agent_collision`` charge failed moves.
* ``timestep`` charges every transition so shorter episodes score higher.
* ``team_completion`` is added to every agent on the transition that
  completes the 
  last target. Each policy therefore observes team success.
  The scalar is also reported once as ``shared_bonus`` so logs do not have
  to infer it by dividing the team return.

Progress is measured against the targets that were open *before* the
transition. Standing on a target just collected has distance 0, so the
arriving step still receives the approach bonus. Distance to some other
remaining target does not erase that bonus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.settings import RewardConfig


@dataclass
class RewardBreakdown:
    """Per-agent reward terms for a single transition."""

    total: np.ndarray
    timestep: np.ndarray
    obstacle: np.ndarray
    agent_collision: np.ndarray
    progress: np.ndarray
    target: np.ndarray
    team: np.ndarray
    shared_bonus: float


def _nearest_distance(position: np.ndarray, targets: np.ndarray) -> int:
    """Manhattan distance from one position to the closest row of ``targets``."""
    delta = np.abs(targets - position.reshape(1, 2)).sum(axis=1)
    return int(delta.min())


def compute_rewards(
    previous_positions: np.ndarray,
    new_positions: np.ndarray,
    previous_completed: np.ndarray,
    new_completed: np.ndarray,
    target_positions: np.ndarray,
    obstacle_hits: np.ndarray,
    agent_hits: np.ndarray,
    config: RewardConfig,
) -> RewardBreakdown:
    """Compute the individual reward vector for one simultaneous transition."""
    n_agents = int(new_positions.shape[0])
    timestep = np.full(n_agents, config.timestep, dtype=np.float64)
    obstacle = np.where(obstacle_hits, config.obstacle_collision, 0.0).astype(np.float64)
    agent_collision = np.where(agent_hits, config.agent_collision, 0.0).astype(np.float64)
    progress = np.zeros(n_agents, dtype=np.float64)
    target_bonus = np.zeros(n_agents, dtype=np.float64)

    open_before = target_positions[~previous_completed]
    if len(open_before) > 0:
        for index in range(n_agents):
            before = _nearest_distance(previous_positions[index], open_before)
            after = _nearest_distance(new_positions[index], open_before)
            progress[index] = config.progress_per_cell * float(before - after)

    newly_done = ~previous_completed & new_completed
    for target_index in np.flatnonzero(newly_done):
        target = target_positions[target_index]
        occupants = np.all(new_positions == target.reshape(1, 2), axis=1)
        target_bonus[occupants] += config.target_reached

    shared_bonus = 0.0
    team = np.zeros(n_agents, dtype=np.float64)
    if (not bool(np.all(previous_completed))) and bool(np.all(new_completed)):
        shared_bonus = float(config.team_completion)
        team[:] = shared_bonus

    total = timestep + obstacle + agent_collision + progress + target_bonus + team
    return RewardBreakdown(
        total=total,
        timestep=timestep,
        obstacle=obstacle,
        agent_collision=agent_collision,
        progress=progress,
        target=target_bonus,
        team=team,
        shared_bonus=shared_bonus,
    )
