"""Dataclasses and YAML loading for the grid-world.

The environment reads only the ``environment`` section. Experimental
hyperparameters live in the same file so later phases share one source
of truth, but Phase 1 does not train a model from those values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class RewardConfig:
    """Numeric weights for the cooperative reward.

    These are hyperparameters. They are not experimental findings.
    """

    target_reached: float = 100.0
    progress_per_cell: float = 5.0
    obstacle_collision: float = -20.0
    agent_collision: float = -15.0
    timestep: float = -1.0
    team_completion: float = 50.0

    def validate(self) -> None:
        values = (
            self.target_reached,
            self.progress_per_cell,
            self.obstacle_collision,
            self.agent_collision,
            self.timestep,
            self.team_completion,
        )
        if not all(isinstance(value, (int, float)) for value in values):
            raise ValueError("Reward weights must be numeric.")
        if any(value != value or abs(value) == float("inf") for value in values):
            raise ValueError("Reward weights must be finite.")
        if self.target_reached <= 0:
            raise ValueError("target_reached must be positive.")
        if self.progress_per_cell < 0:
            raise ValueError("progress_per_cell must be non-negative.")
        if self.obstacle_collision > 0 or self.agent_collision > 0:
            raise ValueError("Collision weights must be penalties (<= 0).")
        if self.timestep > 0:
            raise ValueError("timestep weight must be a penalty or zero.")
        if self.team_completion < 0:
            raise ValueError("team_completion must be non-negative.")


@dataclass(frozen=True)
class EnvConfig:
    """Static settings for one grid-world.

    Attributes:
        grid_size: Height and width of the square grid.
        n_agents: Number of cooperative agents.
        n_targets: Number of targets the team must visit.
        n_obstacles: Number of blocked cells.
        max_steps: Step limit that truncates an unfinished episode.
        visibility_radius: Chebyshev radius of each local observation.
        rewards: Reward weights.
        seed: Seed used when ``reset`` is called without a seed.
    """

    grid_size: int = 15
    n_agents: int = 3
    n_targets: int = 3
    n_obstacles: int = 20
    max_steps: int = 100
    visibility_radius: int = 3
    observation_loss: float = 0.0
    rewards: RewardConfig = RewardConfig()
    seed: int = 42

    def validate(self) -> None:
        if self.grid_size < 5:
            raise ValueError("grid_size must be at least 5.")
        if self.n_agents < 1:
            raise ValueError("n_agents must be at least 1.")
        if self.n_targets < 1:
            raise ValueError("n_targets must be at least 1.")
        if self.n_obstacles < 0:
            raise ValueError("n_obstacles cannot be negative.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        if self.visibility_radius < 1:
            raise ValueError("visibility_radius must be at least 1.")
        if not 0.0 <= float(self.observation_loss) <= 1.0:
            raise ValueError("observation_loss must be between 0 and 1.")
        occupied = self.n_agents + self.n_targets + self.n_obstacles
        if occupied > self.grid_size * self.grid_size:
            raise ValueError("Agents, targets and obstacles do not fit on the grid.")
        # Leave enough free cells that a path is possible in principle.
        if self.n_obstacles > self.grid_size * self.grid_size - self.n_agents - self.n_targets:
            raise ValueError("Too many obstacles for the requested agents and targets.")
        self.rewards.validate()


def load_yaml(path: Path | None = None) -> dict:
    """Load the project YAML file."""
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return loaded


def env_config_from_yaml(path: Path | None = None) -> EnvConfig:
    """Build a validated ``EnvConfig`` from the YAML ``environment`` section."""
    raw = load_yaml(path)
    if "environment" not in raw or not isinstance(raw["environment"], dict):
        raise ValueError("Config is missing the 'environment' mapping.")
    env_raw = raw["environment"]
    reward_raw = env_raw.get("rewards", {})
    if not isinstance(reward_raw, dict):
        raise ValueError("'environment.rewards' must be a mapping.")
    rewards = RewardConfig(
        target_reached=float(reward_raw.get("target_reached", 100.0)),
        progress_per_cell=float(reward_raw.get("progress_per_cell", 5.0)),
        obstacle_collision=float(reward_raw.get("obstacle_collision", -20.0)),
        agent_collision=float(reward_raw.get("agent_collision", -15.0)),
        timestep=float(reward_raw.get("timestep", -1.0)),
        team_completion=float(reward_raw.get("team_completion", 50.0)),
    )
    config = EnvConfig(
        grid_size=int(env_raw.get("grid_size", 15)),
        n_agents=int(env_raw.get("n_agents", 3)),
        n_targets=int(env_raw.get("n_targets", 3)),
        n_obstacles=int(env_raw.get("n_obstacles", 20)),
        max_steps=int(env_raw.get("max_steps", 100)),
        visibility_radius=int(env_raw.get("visibility_radius", 3)),
        observation_loss=float(env_raw.get("observation_loss", 0.0)),
        rewards=rewards,
        seed=int(raw.get("seed", 42)),
    )
    config.validate()
    return config
