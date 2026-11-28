"""History kept for one agent.

The GRU estimator also keeps a recurrent hidden state. This buffer is the
explicit sequence those models are trained on, and it is what a debugging
run can inspect. It never stores the global state.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class ObservationHistory:
    """Fixed-length queue of one agent's observations and previous actions."""

    def __init__(self, horizon: int) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        self.horizon = int(horizon)
        self._obs: deque[np.ndarray] = deque(maxlen=self.horizon)
        self._actions: deque[int] = deque(maxlen=self.horizon)

    def reset(self) -> None:
        self._obs.clear()
        self._actions.clear()

    def push(self, observation: np.ndarray, previous_action: int) -> None:
        self._obs.append(np.asarray(observation, dtype=np.float32).copy())
        self._actions.append(int(previous_action))

    def __len__(self) -> int:
        return len(self._obs)

    def observations(self) -> np.ndarray:
        if not self._obs:
            raise RuntimeError("History is empty.")
        return np.stack(list(self._obs), axis=0)

    def previous_actions(self) -> np.ndarray:
        return np.asarray(self._actions, dtype=np.int64)


def visible_target_labels(
    agent_position: np.ndarray,
    target_positions: np.ndarray,
    target_completed: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels for targets that are inside the agent's current radius.

    Returns ``(open_bits, mask)``. ``open_bits[k]`` is 1 when target ``k``
    is still incomplete. ``mask[k]`` is 1 only when that target cell is
    inside the visibility radius, because completion outside the radius is
    not treated as something the local window can show.
    """
    open_bits = (~np.asarray(target_completed, dtype=bool)).astype(np.float32)
    mask = np.zeros(len(open_bits), dtype=np.float32)
    row, col = int(agent_position[0]), int(agent_position[1])
    for index, position in enumerate(np.asarray(target_positions)):
        distance = max(abs(row - int(position[0])), abs(col - int(position[1])))
        if distance <= radius:
            mask[index] = 1.0
    return open_bits, mask
