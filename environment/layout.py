"""Map generation and layout checks.

Generated maps keep agent cells, target cells and obstacle cells disjoint.
A map is accepted only when every agent cell and every target cell lie in
the same 4-connected free component. Otherwise a target could be walled
off and the episode could not be completed by any policy.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from environment.global_state import GlobalState
from environment.settings import EnvConfig


def _positions_along_row(grid_size: int, count: int, row: int) -> list[tuple[int, int]]:
    """Spread ``count`` columns evenly across one row."""
    if count == 1:
        columns = [grid_size // 2]
    else:
        columns = [round(index * (grid_size - 1) / (count - 1)) for index in range(count)]
    unique: list[int] = []
    for column in columns:
        if column not in unique:
            unique.append(column)
    if len(unique) != count:
        raise ValueError("Could not place distinct positions on this grid size.")
    return [(row, column) for column in unique]


def default_agent_positions(grid_size: int, n_agents: int) -> np.ndarray:
    """Place agents on the top row, including both corners when possible."""
    return np.asarray(_positions_along_row(grid_size, n_agents, row=0), dtype=np.int64)


def default_target_positions(grid_size: int, n_targets: int) -> np.ndarray:
    """Place targets on the bottom row, including both corners when possible."""
    return np.asarray(
        _positions_along_row(grid_size, n_targets, row=grid_size - 1),
        dtype=np.int64,
    )


def _same_free_component(obstacle_mask: np.ndarray, cells: list[tuple[int, int]]) -> bool:
    """Return True when every cell is reachable from the first through free cells."""
    height, width = obstacle_mask.shape
    start = cells[0]
    if obstacle_mask[start]:
        return False
    seen: set[tuple[int, int]] = set()
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        row, col = queue.popleft()
        if (row, col) in seen or obstacle_mask[row, col]:
            continue
        seen.add((row, col))
        for d_row, d_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            next_row, next_col = row + d_row, col + d_col
            if 0 <= next_row < height and 0 <= next_col < width:
                queue.append((next_row, next_col))
    return all(cell in seen for cell in cells)


def validate_layout(state: GlobalState) -> None:
    """Raise ``ValueError`` when a layout breaks the environment rules."""
    size = state.grid_size
    if state.obstacle_mask.shape != (size, size):
        raise ValueError("obstacle_mask shape does not match grid_size.")
    if state.agent_positions.ndim != 2 or state.agent_positions.shape[1] != 2:
        raise ValueError("agent_positions must have shape (n_agents, 2).")
    if state.target_positions.ndim != 2 or state.target_positions.shape[1] != 2:
        raise ValueError("target_positions must have shape (n_targets, 2).")
    if state.target_completed.shape != (state.n_targets,):
        raise ValueError("target_completed must have one entry per target.")

    def _inside(points: np.ndarray, label: str) -> None:
        if np.any(points < 0) or np.any(points >= size):
            raise ValueError(f"{label} contains a cell outside the grid.")

    _inside(state.agent_positions, "agent_positions")
    _inside(state.target_positions, "target_positions")

    agent_cells = [tuple(map(int, pair)) for pair in state.agent_positions]
    target_cells = [tuple(map(int, pair)) for pair in state.target_positions]
    if len(set(agent_cells)) != len(agent_cells):
        raise ValueError("Two agents share a starting cell.")
    if len(set(target_cells)) != len(target_cells):
        raise ValueError("Two targets share a cell.")
    if set(agent_cells) & set(target_cells):
        raise ValueError("An agent starts on a target. Start them one move apart.")
    for row, col in agent_cells + target_cells:
        if state.obstacle_mask[row, col]:
            raise ValueError("An agent or target cell is also an obstacle.")
    if not _same_free_component(state.obstacle_mask, agent_cells + target_cells):
        raise ValueError("Agents and targets are not in the same free component.")


def generate_layout(rng: np.random.Generator, config: EnvConfig, max_attempts: int = 200) -> GlobalState:
    """Sample a reproducible obstacle field around the default start and goal rows.

    The random generator is consumed. Callers that pass the environment
    generator therefore get a deterministic sequence of maps from one seed.
    """
    config.validate()
    agents = default_agent_positions(config.grid_size, config.n_agents)
    targets = default_target_positions(config.grid_size, config.n_targets)
    protected = {tuple(map(int, pair)) for pair in agents}
    protected.update(tuple(map(int, pair)) for pair in targets)

    candidates = [
        (row, col)
        for row in range(config.grid_size)
        for col in range(config.grid_size)
        if (row, col) not in protected
    ]
    if config.n_obstacles > len(candidates):
        raise ValueError("Not enough unprotected cells for the requested obstacles.")

    interest = [tuple(map(int, pair)) for pair in agents] + [tuple(map(int, pair)) for pair in targets]
    for _ in range(max_attempts):
        mask = np.zeros((config.grid_size, config.grid_size), dtype=bool)
        if config.n_obstacles > 0:
            chosen = rng.choice(len(candidates), size=config.n_obstacles, replace=False)
            for index in np.asarray(chosen).tolist():
                row, col = candidates[int(index)]
                mask[row, col] = True
        if _same_free_component(mask, interest):
            state = GlobalState(
                grid_size=config.grid_size,
                agent_positions=agents.copy(),
                obstacle_mask=mask,
                target_positions=targets.copy(),
                target_completed=np.zeros(config.n_targets, dtype=bool),
                timestep=0,
            )
            validate_layout(state)
            return state

    raise RuntimeError(
        "Failed to sample a connected map. Reduce n_obstacles or change the seed."
    )
