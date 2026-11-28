"""Cooperative grid-world.

Transition model
----------------
The simulator stores a global state ``s_t``. A joint action
``a_t = (a_1, ..., a_n)`` produces ``s_{t+1}`` and a reward vector.

Actions
-------
0 stay, 1 up, 2 down, 3 left, 4 right.

Collision rules
---------------
Moves are simultaneous.

* A move that would leave the grid is rejected. The agent stays. This is
  an invalid move, not an obstacle collision.
* A move into an obstacle is rejected. The agent stays and is charged the
  obstacle penalty.
* A move into a cell occupied at time ``t`` is rejected, even if the other
  agent also leaves that cell. Agents therefore cannot swap through each
  other. The agent stays and is charged the agent-collision penalty.
* If several agents select the same free cell, all of those moves are
  rejected and each of those agents is charged the agent-collision penalty.

An episode terminates when every target has been visited. It truncates
when ``max_steps`` transitions have been applied without that success.
Calling ``step`` after either outcome raises ``RuntimeError``.

The objects returned by ``get_local_observation`` are the only per-agent
views. ``get_global_state`` is for the simulator, tests, the visualiser
and the future centralized critic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from agents.agent import Agent
from environment.global_state import GlobalState, global_feature_vector
from environment.layout import generate_layout, validate_layout
from environment.observations import (
    AgentObservation,
    all_local_observations,
    apply_observation_loss,
)
from environment.rewards import RewardBreakdown, compute_rewards
from environment.settings import EnvConfig, env_config_from_yaml

# (row delta, column delta). Up decreases the row index.
ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),
    1: (-1, 0),
    2: (1, 0),
    3: (0, -1),
    4: (0, 1),
}
ACTION_NAMES: dict[int, str] = {
    0: "stay",
    1: "up",
    2: "down",
    3: "left",
    4: "right",
}
N_ACTIONS = 5


class GridWorld:
    """15 x 15 cooperative grid by default, with sizes coming from config."""

    def __init__(self, config: EnvConfig) -> None:
        config.validate()
        self.config = config
        self.agents: tuple[Agent, ...] = Agent.roster(config.n_agents)
        self._rng = np.random.default_rng(config.seed)
        self._state: GlobalState | None = None
        self._done = False
        self.observation_loss = float(config.observation_loss)
        self._obs_cache: tuple[int, float, list[AgentObservation]] | None = None

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> GridWorld:
        """Construct an environment from ``configs/config.yaml``."""
        return cls(env_config_from_yaml(path))

    @property
    def state(self) -> GlobalState:
        if self._state is None:
            raise RuntimeError("Call reset() before reading the environment state.")
        return self._state

    def reset(
        self,
        seed: int | None = None,
        layout: GlobalState | None = None,
    ) -> tuple[list[AgentObservation], dict]:
        """Start an episode.

        Passing ``seed`` rebuilds the random generator, so the following
        sequence of generated maps is reproducible. Calling ``reset`` again
        without a seed continues that stream and usually yields a new map.

        ``layout`` injects a fully specified map. Tests use this so a
        collision check does not depend on random obstacles. The supplied
        layout is copied and its timestep is set to 0.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if layout is None:
            self._state = generate_layout(self._rng, self.config)
        else:
            self._state = layout.copy()
            self._state.timestep = 0
            self._state.target_completed = np.zeros(layout.n_targets, dtype=bool)
            validate_layout(self._state)
            if self._state.n_agents != self.config.n_agents:
                raise ValueError("Injected layout has a different agent count.")
            if self._state.n_targets != self.config.n_targets:
                raise ValueError("Injected layout has a different target count.")
            if self._state.grid_size != self.config.grid_size:
                raise ValueError("Injected layout has a different grid size.")
        self._done = False
        self._obs_cache = None
        return self.get_all_local_observations(), self._info(
            reward=None,
            terminated=False,
            truncated=False,
            invalid_moves=0,
        )

    def step(
        self,
        actions: np.ndarray | list[int],
    ) -> tuple[list[AgentObservation], np.ndarray, bool, dict]:
        """Apply one joint action.

        Returns:
            observations: Local view of each agent after the transition.
            rewards: Float vector of shape ``(n_agents,)``. The shared team
                bonus, when it occurs, is already included in every entry.
            done: True when the episode has terminated or truncated.
            info: Diagnostics, including a reward breakdown.
        """
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is finished. Call reset() before step().")

        joint = self._parse_actions(actions)
        previous = self._state.copy()
        proposed, obstacle_hits, agent_hits, invalid_moves = self._resolve_actions(
            previous.agent_positions,
            previous.obstacle_mask,
            joint,
        )

        self._state.agent_positions = proposed
        self._mark_completed_targets()
        self._state.timestep = previous.timestep + 1
        self._obs_cache = None

        reward = compute_rewards(
            previous_positions=previous.agent_positions,
            new_positions=self._state.agent_positions,
            previous_completed=previous.target_completed,
            new_completed=self._state.target_completed,
            target_positions=self._state.target_positions,
            obstacle_hits=obstacle_hits,
            agent_hits=agent_hits,
            config=self.config.rewards,
        )
        terminated = bool(np.all(self._state.target_completed))
        truncated = (not terminated) and self._state.timestep >= self.config.max_steps
        self._done = terminated or truncated
        info = self._info(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            invalid_moves=int(np.sum(invalid_moves)),
        )
        info["obstacle_collisions"] = int(np.sum(obstacle_hits))
        info["agent_collisions"] = int(np.sum(agent_hits))
        return self.get_all_local_observations(), reward.total.copy(), self._done, info

    def get_global_state(self) -> GlobalState:
        """Copy of the full state. Modifying it does not affect the simulator."""
        return self.state.copy()

    def get_global_feature_vector(self) -> np.ndarray:
        """Critic-only feature vector. Actors must not consume this."""
        return global_feature_vector(self.state)

    def set_observation_loss(self, loss: float) -> None:
        """Set the fraction of visible cells dropped on every observation."""
        if loss < 0.0 or loss > 1.0:
            raise ValueError("observation loss must be between 0 and 1.")
        self.observation_loss = float(loss)
        self._obs_cache = None

    def get_local_observation(self, agent_id: int) -> AgentObservation:
        """Observation the decentralized actor for ``agent_id`` may use."""
        observations = self.get_all_local_observations()
        if agent_id < 0 or agent_id >= len(observations):
            raise IndexError(f"agent_id {agent_id} is outside 0..{len(observations) - 1}.")
        return observations[agent_id]

    def get_all_local_observations(self) -> list[AgentObservation]:
        """Local views after observation loss, cached once per timestep.

        Callers receive copies. Changing a returned array does not change
        the cached view or a later call in the same timestep.
        """
        assert self._state is not None
        if (
            self._obs_cache is not None
            and self._obs_cache[0] == self._state.timestep
            and self._obs_cache[1] == self.observation_loss
        ):
            cached = self._obs_cache[2]
        else:
            clean = all_local_observations(self._state, self.config.visibility_radius)
            if self.observation_loss > 0.0:
                shown = [
                    apply_observation_loss(observation, self.observation_loss, self._rng)
                    for observation in clean
                ]
            else:
                shown = clean
            self._obs_cache = (self._state.timestep, self.observation_loss, shown)
            cached = shown
        return [
            AgentObservation(
                agent_id=observation.agent_id,
                position=observation.position,
                local_grid=observation.local_grid.copy(),
                flat=observation.flat.copy(),
            )
            for observation in cached
        ]

    def _parse_actions(self, actions: np.ndarray | list[int]) -> np.ndarray:
        try:
            parsed = np.asarray(actions)
        except (TypeError, ValueError) as exc:
            raise ValueError("actions must be a sequence of integers.") from exc
        if parsed.shape != (self.config.n_agents,):
            raise ValueError(
                f"Expected {self.config.n_agents} actions, received shape {parsed.shape}."
            )
        if not np.issubdtype(parsed.dtype, np.integer):
            raise ValueError("actions must be integers in {0, 1, 2, 3, 4}.")
        if np.any(parsed < 0) or np.any(parsed >= N_ACTIONS):
            raise ValueError("actions must be integers in {0, 1, 2, 3, 4}.")
        return parsed.astype(np.int64)

    def _resolve_actions(
        self,
        positions: np.ndarray,
        obstacle_mask: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_agents = positions.shape[0]
        proposed = positions.copy()
        obstacle_hits = np.zeros(n_agents, dtype=bool)
        agent_hits = np.zeros(n_agents, dtype=bool)
        invalid_moves = np.zeros(n_agents, dtype=bool)
        occupied = {tuple(map(int, pair)) for pair in positions}
        size = obstacle_mask.shape[0]

        for index, action in enumerate(actions.tolist()):
            d_row, d_col = ACTION_DELTAS[int(action)]
            row = int(positions[index, 0])
            col = int(positions[index, 1])
            next_row = row + d_row
            next_col = col + d_col
            if (next_row, next_col) == (row, col):
                continue
            if not (0 <= next_row < size and 0 <= next_col < size):
                invalid_moves[index] = True
                continue
            if obstacle_mask[next_row, next_col]:
                obstacle_hits[index] = True
                continue
            if (next_row, next_col) in occupied:
                agent_hits[index] = True
                continue
            proposed[index, 0] = next_row
            proposed[index, 1] = next_col

        buckets: dict[tuple[int, int], list[int]] = {}
        for index in range(n_agents):
            key = (int(proposed[index, 0]), int(proposed[index, 1]))
            buckets.setdefault(key, []).append(index)
        for indices in buckets.values():
            if len(indices) > 1:
                for index in indices:
                    agent_hits[index] = True
                    proposed[index] = positions[index]
        return proposed, obstacle_hits, agent_hits, invalid_moves

    def _mark_completed_targets(self) -> None:
        assert self._state is not None
        agent_cells = {tuple(map(int, pair)) for pair in self._state.agent_positions}
        for index, position in enumerate(self._state.target_positions):
            if tuple(map(int, position)) in agent_cells:
                self._state.target_completed[index] = True

    def _info(
        self,
        reward: RewardBreakdown | None,
        terminated: bool,
        truncated: bool,
        invalid_moves: int,
    ) -> dict:
        assert self._state is not None
        info: dict = {
            "timestep": int(self._state.timestep),
            "terminated": terminated,
            "truncated": truncated,
            "success": terminated,
            "targets_completed": int(np.sum(self._state.target_completed)),
            "n_targets": int(self._state.n_targets),
            "invalid_moves": invalid_moves,
            "grid_size": int(self._state.grid_size),
            "visibility_radius": int(self.config.visibility_radius),
            "observation_loss": float(self.observation_loss),
            "local_feature_dim": int(self.get_local_observation(0).feature_dim),
            "global_feature_dim": int(self.get_global_feature_vector().shape[0]),
        }
        if reward is None:
            info["shared_bonus"] = 0.0
            info["reward_parts"] = {}
        else:
            info["shared_bonus"] = reward.shared_bonus
            info["reward_parts"] = {
                "timestep": reward.timestep.copy(),
                "obstacle": reward.obstacle.copy(),
                "agent_collision": reward.agent_collision.copy(),
                "progress": reward.progress.copy(),
                "target": reward.target.copy(),
                "team": reward.team.copy(),
            }
        return info

    def render_ascii(self) -> str:
        """Return a text map. Agents overwrite targets and obstacles do not move."""
        state = self.state
        glyphs = [["." for _ in range(state.grid_size)] for _ in range(state.grid_size)]
        for row, col in np.argwhere(state.obstacle_mask):
            glyphs[int(row)][int(col)] = "#"
        for index, (row, col) in enumerate(state.target_positions):
            glyphs[int(row)][int(col)] = "x" if state.target_completed[index] else "T"
        for agent, (row, col) in zip(self.agents, state.agent_positions):
            glyphs[int(row)][int(col)] = agent.name
        header = f"t={state.timestep:03d}  targets={int(np.sum(state.target_completed))}/{state.n_targets}"
        body = "\n".join(" ".join(row) for row in glyphs)
        return header + "\n" + body


def observation_is_local(observation: AgentObservation, state: GlobalState, radius: int) -> bool:
    """Helper used by tests: an off-window obstacle must not appear locally.

    This does not by itself prove partial observability for every map. It
    checks the structural claim for one obstacle that is farther than
    ``radius`` from the observing agent.
    """
    row, col = observation.position
    far = None
    for obstacle_row, obstacle_col in np.argwhere(state.obstacle_mask):
        distance = max(abs(int(obstacle_row) - row), abs(int(obstacle_col) - col))
        if distance > radius:
            far = (int(obstacle_row), int(obstacle_col))
            break
    if far is None:
        return True
    # Rebuild the set of world cells present in the window and compare.
    visible_obstacles = set()
    side = observation.window
    for local_row in range(side):
        for local_col in range(side):
            if observation.local_grid[0, local_row, local_col] > 0.5:
                world_row = row + local_row - radius
                world_col = col + local_col - radius
                visible_obstacles.add((world_row, world_col))
    return far not in visible_obstacles


def summarise_step(info: Mapping[str, object], rewards: np.ndarray) -> str:
    """One-line description of a transition for the terminal visualiser."""
    parts = info.get("reward_parts", {})
    progress = parts.get("progress")
    progress_text = ""
    if isinstance(progress, np.ndarray):
        progress_text = " progress=" + np.array2string(progress, precision=1)
    return (
        f"t={info['timestep']:03d} reward={np.array2string(rewards, precision=1)} "
        f"targets={info['targets_completed']}/{info['n_targets']}"
        f"{progress_text} done={bool(info['terminated'] or info['truncated'])}"
    )
