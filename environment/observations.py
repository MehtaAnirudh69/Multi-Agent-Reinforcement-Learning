"""Local observations with an explicit visibility mask.

Phase 1 gives every agent a square window centred on itself. Cells outside
the grid, or outside the visibility radius, are not filled with a guessed
value. Their visibility entry is 0 and every feature entry is 0. A visible
empty cell has visibility 1 and feature values 0. That distinction is what
a later estimator needs in order to tell "not seen" from "seen and empty".

Stochastic observation dropout is not applied here. Phase 2 will mask extra
cells and record the loss rate. The channel layout below is already stable
enough for that change.

The flat vector is the numeric observation an estimator or an actor can
consume. It is not the global state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.global_state import GlobalState


# Channel order inside ``local_grid``.
CHANNEL_OBSTACLE = 0
CHANNEL_TARGET = 1
CHANNEL_TEAMMATE = 2
CHANNEL_SELF = 3
CHANNEL_VISIBLE = 4
CHANNEL_NAMES: tuple[str, ...] = (
    "obstacle",
    "target",
    "teammate",
    "self",
    "visible",
)
N_CHANNELS = len(CHANNEL_NAMES)


@dataclass
class AgentObservation:
    """What one agent is allowed to condition on at this timestep."""

    agent_id: int
    position: tuple[int, int]
    local_grid: np.ndarray  # float32, shape (5, window, window)
    flat: np.ndarray  # float32, local grid plus normalized position
    channels: tuple[str, ...] = CHANNEL_NAMES

    @property
    def window(self) -> int:
        return int(self.local_grid.shape[-1])

    @property
    def feature_dim(self) -> int:
        return int(self.flat.shape[0])


def window_size(radius: int) -> int:
    """Side length of the local window for a Chebyshev radius."""
    if radius < 1:
        raise ValueError("radius must be at least 1.")
    return 2 * radius + 1


def flat_dimension(radius: int) -> int:
    """Length of the flat local observation, including own position."""
    side = window_size(radius)
    return N_CHANNELS * side * side + 2


def local_observation(state: GlobalState, agent_id: int, radius: int) -> AgentObservation:
    """Extract agent ``agent_id``'s masked local view.

    The window is centred on the agent. A cell at Chebyshev distance
    greater than ``radius`` is never written, because it is outside the
    window. A window cell that falls off the grid keeps the default zeros
    and therefore has ``visible = 0``.
    """
    if agent_id < 0 or agent_id >= state.n_agents:
        raise IndexError(f"agent_id {agent_id} is outside 0..{state.n_agents - 1}.")
    side = window_size(radius)
    grid = np.zeros((N_CHANNELS, side, side), dtype=np.float32)
    row, col = (int(state.agent_positions[agent_id, 0]), int(state.agent_positions[agent_id, 1]))

    open_targets = {
        (int(pos[0]), int(pos[1]))
        for pos, done in zip(state.target_positions, state.target_completed)
        if not done
    }
    teammates = {
        (int(pos[0]), int(pos[1]))
        for index, pos in enumerate(state.agent_positions)
        if index != agent_id
    }

    for local_row in range(side):
        for local_col in range(side):
            world_row = row + local_row - radius
            world_col = col + local_col - radius
            if not (0 <= world_row < state.grid_size and 0 <= world_col < state.grid_size):
                continue
            grid[CHANNEL_VISIBLE, local_row, local_col] = 1.0
            if state.obstacle_mask[world_row, world_col]:
                grid[CHANNEL_OBSTACLE, local_row, local_col] = 1.0
            if (world_row, world_col) in open_targets:
                grid[CHANNEL_TARGET, local_row, local_col] = 1.0
            if (world_row, world_col) in teammates:
                grid[CHANNEL_TEAMMATE, local_row, local_col] = 1.0
            if world_row == row and world_col == col:
                grid[CHANNEL_SELF, local_row, local_col] = 1.0

    scale = float(state.grid_size - 1)
    position = np.array([row / scale, col / scale], dtype=np.float32)
    flat = np.concatenate([grid.reshape(-1), position])
    return AgentObservation(
        agent_id=agent_id,
        position=(row, col),
        local_grid=grid,
        flat=flat,
    )


def apply_observation_loss(
    observation: AgentObservation,
    loss: float,
    rng: np.random.Generator,
) -> AgentObservation:
    """Drop a fraction of currently visible cells.

    Dropped cells are set to zero on every channel, including ``visible``.
    A later model can therefore tell three situations apart:

    * visible and empty: ``visible = 1`` and the other channels are 0
    * visible and occupied: ``visible = 1`` and a feature channel is 1
    * missing: ``visible = 0`` and every feature channel is 0

    The two proprioceptive position values at the end of ``flat`` stay.
    They are the agent's own coordinates, not a cell of the external sensor.
    ``loss`` is the probability in ``{0, 0.2, 0.4, 0.6}``; any value in
    ``[0, 1]`` is accepted. Zero loss returns a copy unchanged.
    """
    if loss < 0.0 or loss > 1.0:
        raise ValueError("observation loss must be between 0 and 1.")
    grid = observation.local_grid.copy()
    if loss > 0.0:
        visible_cells = np.argwhere(grid[CHANNEL_VISIBLE] > 0.5)
        n_drop = int(round(float(loss) * len(visible_cells)))
        if n_drop > 0:
            picked = rng.choice(len(visible_cells), size=n_drop, replace=False)
            for index in np.atleast_1d(picked):
                local_row, local_col = visible_cells[int(index)]
                grid[:, int(local_row), int(local_col)] = 0.0
    position = np.asarray(observation.flat[-2:], dtype=np.float32).copy()
    flat = np.concatenate([grid.reshape(-1), position])
    return AgentObservation(
        agent_id=observation.agent_id,
        position=observation.position,
        local_grid=grid,
        flat=flat,
    )


def all_local_observations(state: GlobalState, radius: int) -> list[AgentObservation]:
    """Local observation of every agent, in agent index order."""
    return [local_observation(state, agent_id, radius) for agent_id in range(state.n_agents)]
