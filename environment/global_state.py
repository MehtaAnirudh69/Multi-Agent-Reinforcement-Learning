"""Full simulator state.

The global state is available to the environment and, in later phases, to
the centralized critic during training. Decentralized actors must not
receive this object or ``global_feature_vector``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GlobalState:
    """Complete, fully observable description of one timestep.

    Coordinates are ``(row, column)`` with ``(0, 0)`` at the top-left.
    Row increases downward and column increases to the right.
    """

    grid_size: int
    agent_positions: np.ndarray  # int, shape (n_agents, 2)
    obstacle_mask: np.ndarray  # bool, shape (grid_size, grid_size)
    target_positions: np.ndarray  # int, shape (n_targets, 2)
    target_completed: np.ndarray  # bool, shape (n_targets,)
    timestep: int

    def __post_init__(self) -> None:
        self.agent_positions = np.asarray(self.agent_positions, dtype=np.int64)
        self.obstacle_mask = np.asarray(self.obstacle_mask, dtype=bool)
        self.target_positions = np.asarray(self.target_positions, dtype=np.int64)
        self.target_completed = np.asarray(self.target_completed, dtype=bool)
        self.timestep = int(self.timestep)

    @property
    def n_agents(self) -> int:
        return int(self.agent_positions.shape[0])

    @property
    def n_targets(self) -> int:
        return int(self.target_positions.shape[0])

    def copy(self) -> GlobalState:
        """Return an independent copy safe for callers to modify."""
        return GlobalState(
            grid_size=self.grid_size,
            agent_positions=self.agent_positions.copy(),
            obstacle_mask=self.obstacle_mask.copy(),
            target_positions=self.target_positions.copy(),
            target_completed=self.target_completed.copy(),
            timestep=self.timestep,
        )


def global_feature_vector(state: GlobalState) -> np.ndarray:
    """Flatten the global state for a future centralized critic.

    Layout, in order:
    1. Agent positions, each divided by ``grid_size - 1``.
    2. Obstacle mask, row-major.
    3. Incomplete-target occupancy, row-major.
    4. Target completion bits.

    This vector is not an actor input.
    """
    scale = float(state.grid_size - 1)
    positions = state.agent_positions.astype(np.float32).reshape(-1) / scale
    obstacles = state.obstacle_mask.astype(np.float32).reshape(-1)
    target_map = np.zeros(state.grid_size * state.grid_size, dtype=np.float32)
    for is_done, position in zip(state.target_completed, state.target_positions):
        if not is_done:
            index = int(position[0]) * state.grid_size + int(position[1])
            target_map[index] = 1.0
    completed = state.target_completed.astype(np.float32)
    return np.concatenate([positions, obstacles, target_map, completed])
