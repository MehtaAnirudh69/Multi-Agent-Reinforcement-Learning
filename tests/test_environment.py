"""Phase 1 tests: transitions, collisions, termination, observations, rewards."""

from __future__ import annotations

import numpy as np
import pytest

from environment import GridWorld
from environment.global_state import GlobalState, global_feature_vector
from environment.grid_world import observation_is_local
from environment.observations import flat_dimension
from environment.settings import EnvConfig, RewardConfig


def make_env(**overrides) -> GridWorld:
    """Small configurable environment. Defaults match the project task size."""
    values = dict(
        grid_size=15,
        n_agents=3,
        n_targets=3,
        n_obstacles=0,
        max_steps=50,
        visibility_radius=3,
        seed=42,
    )
    values.update(overrides)
    return GridWorld(EnvConfig(**values))


def layout(
    agents: list[tuple[int, int]],
    targets: list[tuple[int, int]],
    obstacles: list[tuple[int, int]] | None = None,
    grid_size: int = 15,
) -> GlobalState:
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    for row, col in obstacles or []:
        mask[row, col] = True
    return GlobalState(
        grid_size=grid_size,
        agent_positions=np.asarray(agents, dtype=np.int64),
        obstacle_mask=mask,
        target_positions=np.asarray(targets, dtype=np.int64),
        target_completed=np.zeros(len(targets), dtype=bool),
        timestep=0,
    )


def test_default_config_builds_a_15_by_15_world_with_three_agents() -> None:
    env = GridWorld.from_yaml()
    observations, info = env.reset(seed=42)
    state = env.get_global_state()
    assert state.grid_size == 15
    assert state.obstacle_mask.shape == (15, 15)
    assert state.n_agents == 3
    assert state.n_targets == 3
    assert int(np.sum(state.obstacle_mask)) == 20
    assert [agent.name for agent in env.agents] == ["A", "B", "C"]
    assert len(observations) == 3
    assert info["success"] is False
    starts = [tuple(pair) for pair in state.agent_positions]
    assert starts == [(0, 0), (0, 7), (0, 14)]
    assert [tuple(pair) for pair in state.target_positions] == [(14, 0), (14, 7), (14, 14)]


def test_same_seed_replays_the_same_map_sequence() -> None:
    first = GridWorld.from_yaml()
    second = GridWorld.from_yaml()
    first.reset(seed=42)
    second.reset(seed=42)
    assert np.array_equal(
        first.get_global_state().obstacle_mask,
        second.get_global_state().obstacle_mask,
    )
    episode_one = first.get_global_state().obstacle_mask.copy()
    first.reset()
    second.reset()
    assert np.array_equal(
        first.get_global_state().obstacle_mask,
        second.get_global_state().obstacle_mask,
    )
    # The stream continues, so the next episode is a different connected map.
    assert not np.array_equal(first.get_global_state().obstacle_mask, episode_one)
    fresh = GridWorld.from_yaml()
    fresh.reset(seed=42)
    assert np.array_equal(fresh.get_global_state().obstacle_mask, episode_one)


def test_reset_returns_independent_global_state() -> None:
    env = make_env()
    env.reset(seed=1)
    exposed = env.get_global_state()
    exposed.agent_positions[0, 0] = 9
    assert env.get_global_state().agent_positions[0, 0] != 9


def test_stay_up_down_left_right_and_boundary() -> None:
    env = make_env(grid_size=8, max_steps=10)
    fixed = layout(
        agents=[(1, 1), (0, 3), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, rewards, done, info = env.step([0, 0, 0])
    assert [tuple(pair) for pair in env.get_global_state().agent_positions] == [
        (1, 1),
        (0, 3),
        (0, 7),
    ]
    assert done is False
    assert np.allclose(rewards, [-1.0, -1.0, -1.0])

    env.reset(layout=fixed)
    env.step([1, 0, 0])  # A tries to move up from row 1 to row 0
    assert tuple(env.get_global_state().agent_positions[0]) == (0, 1)

    env.reset(layout=fixed)
    env.step([2, 0, 0])
    assert tuple(env.get_global_state().agent_positions[0]) == (2, 1)

    env.reset(layout=fixed)
    env.step([3, 0, 0])
    assert tuple(env.get_global_state().agent_positions[0]) == (1, 0)

    env.reset(layout=fixed)
    env.step([4, 0, 0])
    assert tuple(env.get_global_state().agent_positions[0]) == (1, 2)

    # A is on the top row in this layout variant and cannot move up.
    top = layout(
        agents=[(0, 1), (0, 3), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        grid_size=8,
    )
    env.reset(layout=top)
    _, rewards, _, info = env.step([1, 0, 0])
    assert tuple(env.get_global_state().agent_positions[0]) == (0, 1)
    assert info["invalid_moves"] == 1
    assert rewards[0] == pytest.approx(-1.0)


def test_obstacle_blocks_movement_and_charges_penalty() -> None:
    env = make_env(grid_size=8)
    fixed = layout(
        agents=[(1, 1), (0, 3), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        obstacles=[(1, 2)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, rewards, done, info = env.step([4, 0, 0])
    assert tuple(env.get_global_state().agent_positions[0]) == (1, 1)
    assert info["obstacle_collisions"] == 1
    assert rewards[0] == pytest.approx(-21.0)
    assert done is False
    parts = info["reward_parts"]
    assert np.allclose(
        parts["timestep"] + parts["obstacle"] + parts["agent_collision"] + parts["progress"] + parts["target"] + parts["team"],
        rewards,
    )


def test_agent_cannot_enter_an_occupied_cell_or_swap() -> None:
    env = make_env(grid_size=8)
    fixed = layout(
        agents=[(1, 1), (1, 2), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    # A moves right into B, while B moves farther right. A is blocked.
    _, rewards, _, info = env.step([4, 4, 0])
    positions = [tuple(pair) for pair in env.get_global_state().agent_positions]
    assert positions == [(1, 1), (1, 3), (0, 7)]
    assert info["agent_collisions"] == 1
    assert rewards[0] == pytest.approx(-16.0)
    assert rewards[1] == pytest.approx(4.0)

    env.reset(layout=fixed)
    # Swap attempt: both stay and both are charged.
    _, rewards, _, info = env.step([4, 3, 0])
    assert [tuple(pair) for pair in env.get_global_state().agent_positions] == [
        (1, 1),
        (1, 2),
        (0, 7),
    ]
    assert info["agent_collisions"] == 2
    assert rewards[0] == pytest.approx(-16.0)
    assert rewards[1] == pytest.approx(-16.0)


def test_two_agents_cannot_claim_the_same_free_cell() -> None:
    env = make_env(grid_size=8)
    fixed = layout(
        agents=[(1, 1), (1, 3), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, rewards, _, info = env.step([4, 3, 0])
    assert [tuple(pair) for pair in env.get_global_state().agent_positions] == [
        (1, 1),
        (1, 3),
        (0, 7),
    ]
    assert info["agent_collisions"] == 2
    assert rewards[0] == pytest.approx(-16.0)
    assert rewards[1] == pytest.approx(-16.0)


def test_reaching_every_target_terminates_with_documented_reward() -> None:
    env = make_env(grid_size=8, max_steps=5)
    fixed = layout(
        agents=[(1, 0), (1, 3), (1, 7)],
        targets=[(2, 0), (2, 3), (2, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, rewards, done, info = env.step([2, 2, 2])
    assert done is True
    assert info["terminated"] is True
    assert info["truncated"] is False
    assert info["success"] is True
    assert info["targets_completed"] == 3
    assert info["shared_bonus"] == pytest.approx(50.0)
    # +5 progress, +100 target, +50 team, -1 time.
    assert np.allclose(rewards, [154.0, 154.0, 154.0])
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0])


def test_time_limit_truncates_without_claiming_success() -> None:
    env = make_env(grid_size=8, max_steps=2)
    fixed = layout(
        agents=[(1, 1), (0, 3), (0, 7)],
        targets=[(7, 0), (7, 3), (7, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, _, done, info = env.step([0, 0, 0])
    assert done is False
    assert info["truncated"] is False
    _, _, done, info = env.step([0, 0, 0])
    assert done is True
    assert info["truncated"] is True
    assert info["terminated"] is False
    assert info["success"] is False


def test_invalid_actions_and_step_before_reset_are_rejected() -> None:
    env = make_env(grid_size=8)
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0])
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step([0, 0])
    with pytest.raises(ValueError):
        env.step([0, 0, 5])
    with pytest.raises(ValueError):
        env.step([0.2, 0.0, 0.0])


def test_local_observation_hides_distant_cells_and_marks_visibility() -> None:
    env = make_env(grid_size=15, visibility_radius=2)
    fixed = layout(
        agents=[(7, 7), (0, 3), (0, 14)],
        targets=[(14, 0), (14, 7), (14, 14)],
        obstacles=[(0, 0), (7, 6)],
    )
    observations, _ = env.reset(layout=fixed)
    own = observations[0]
    assert own.local_grid.shape == (5, 5, 5)
    assert own.feature_dim == flat_dimension(2)
    assert own.feature_dim == 5 * 5 * 5 + 2
    # Centre of the window is the agent, and it is visible.
    assert own.local_grid[3, 2, 2] == pytest.approx(1.0)
    assert own.local_grid[4, 2, 2] == pytest.approx(1.0)
    # Obstacle one cell to the left is inside the radius.
    assert own.local_grid[0, 2, 1] == pytest.approx(1.0)
    assert observation_is_local(own, env.get_global_state(), radius=2)
    # The distant obstacle at (0, 0) is not a visible obstacle cell.
    visible_obstacle_count = int(np.sum(own.local_grid[0] > 0.5))
    assert visible_obstacle_count == 1

    corner_env = make_env(grid_size=15, visibility_radius=3)
    corner = layout(
        agents=[(0, 0), (0, 7), (0, 14)],
        targets=[(14, 0), (14, 7), (14, 14)],
    )
    corner_observations, info = corner_env.reset(layout=corner)
    # A 7 x 7 window at the origin contains only a 4 x 4 on-grid block.
    assert np.sum(corner_observations[0].local_grid[4]) == pytest.approx(16.0)
    assert info["local_feature_dim"] == 5 * 7 * 7 + 2
    assert info["local_feature_dim"] < info["global_feature_dim"]
    # Three separated agents do not receive the same local grid.
    assert not np.array_equal(corner_observations[0].flat, corner_observations[1].flat)
    assert not np.array_equal(corner_observations[1].flat, corner_observations[2].flat)


def test_global_vector_is_separate_from_the_actor_observation() -> None:
    env = GridWorld.from_yaml()
    env.reset(seed=7)
    local = env.get_local_observation(0).flat
    critic_vector = env.get_global_feature_vector()
    assert critic_vector.shape != local.shape
    assert np.array_equal(critic_vector, global_feature_vector(env.get_global_state()))
    # Mutating the returned observation must not change the simulator.
    local[0] = 99.0
    assert env.get_local_observation(0).flat[0] != pytest.approx(99.0)


def test_random_rollout_never_occupies_an_obstacle_or_a_shared_cell() -> None:
    env = GridWorld.from_yaml()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    seen_reward = False
    for _ in range(40):
        actions = rng.integers(0, 5, size=3)
        _, rewards, done, _ = env.step(actions)
        seen_reward = seen_reward or bool(np.any(rewards != 0))
        state = env.get_global_state()
        cells = [tuple(map(int, pair)) for pair in state.agent_positions]
        assert len(set(cells)) == 3
        for row, col in cells:
            assert not bool(state.obstacle_mask[row, col])
        if done:
            break
    assert seen_reward


def test_ascii_map_contains_agents_targets_and_obstacles() -> None:
    env = GridWorld.from_yaml()
    env.reset(seed=42)
    text = env.render_ascii()
    for token in ("A", "B", "C", "T", "#"):
        assert token in text


def test_reward_weights_can_be_changed_without_editing_the_environment() -> None:
    custom = RewardConfig(target_reached=10.0, progress_per_cell=0.0, team_completion=0.0, timestep=0.0)
    env = GridWorld(
        EnvConfig(
            grid_size=8,
            n_agents=3,
            n_targets=3,
            n_obstacles=0,
            max_steps=5,
            visibility_radius=2,
            rewards=custom,
            seed=1,
        )
    )
    fixed = layout(
        agents=[(1, 0), (1, 3), (1, 7)],
        targets=[(2, 0), (2, 3), (2, 7)],
        grid_size=8,
    )
    env.reset(layout=fixed)
    _, rewards, done, _ = env.step([2, 2, 2])
    assert done is True
    assert np.allclose(rewards, [10.0, 10.0, 10.0])


def test_rollout_figure_is_written(tmp_path) -> None:
    from environment.visualize import save_rollout_figure

    output = tmp_path / "rollout.png"
    frames = save_rollout_figure(output, seed=42, n_frames=2, frame_stride=2)
    assert output.is_file()
    assert output.stat().st_size > 1000
    assert len(frames) == 2
    assert "A" in frames[0]
