"""Legal-action mask from one agent's own observation.

Stay is always legal. A step off the grid is illegal, and the agent's own
normalized position is enough to know that. A step into a cell that this
observation marks as an obstacle or a teammate is also illegal. Cells the
sensor did not return (visibility 0, including observation dropout) are
left legal: masking those would use information the agent does not have.
"""

from __future__ import annotations

import numpy as np

from environment.grid_world import ACTION_DELTAS, N_ACTIONS
from environment.observations import CHANNEL_OBSTACLE, CHANNEL_TEAMMATE, N_CHANNELS


def local_action_mask(observations: np.ndarray, grid_size: int, radius: int) -> np.ndarray:
    """Boolean mask of shape ``(n_agents, 5)``. True means the action is allowed."""
    if radius < 1:
        raise ValueError("radius must be at least 1.")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    flat = np.asarray(observations, dtype=np.float32)
    if flat.ndim != 2:
        raise ValueError("observations must have shape (n_agents, feature_dim).")
    side = 2 * radius + 1
    grid_length = N_CHANNELS * side * side
    if flat.shape[1] != grid_length + 2:
        raise ValueError("observation width does not match the visibility radius.")

    mask = np.ones((flat.shape[0], N_ACTIONS), dtype=bool)
    scale = float(grid_size - 1)
    for index in range(flat.shape[0]):
        grid = flat[index, :grid_length].reshape(N_CHANNELS, side, side)
        row = int(np.rint(float(flat[index, -2]) * scale))
        col = int(np.rint(float(flat[index, -1]) * scale))
        for action, (d_row, d_col) in ACTION_DELTAS.items():
            if action == 0:
                continue
            next_row = row + d_row
            next_col = col + d_col
            if not (0 <= next_row < grid_size and 0 <= next_col < grid_size):
                mask[index, action] = False
                continue
            local_row = next_row - row + radius
            local_col = next_col - col + radius
            blocked = grid[CHANNEL_OBSTACLE, local_row, local_col] > 0.5
            occupied = grid[CHANNEL_TEAMMATE, local_row, local_col] > 0.5
            if blocked or occupied:
                mask[index, action] = False
        if not bool(mask[index].any()):
            mask[index, 0] = True
    return mask
