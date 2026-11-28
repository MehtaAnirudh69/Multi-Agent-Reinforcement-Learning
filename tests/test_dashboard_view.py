"""The dashboard markup has to reflect the real grid, not a static drawing."""

from __future__ import annotations

from environment import GridWorld
from dashboard.grid_view import render_board, render_local


def test_board_shows_three_agents_obstacles_and_targets() -> None:
    env = GridWorld.from_yaml()
    env.reset(seed=42)
    html = render_board(env.get_global_state(), env.agents)
    for name in ("A", "B", "C"):
        assert f">{name}</span>" in html
    assert html.count("obstacle") == 20
    assert html.count("★") == 3
    assert "✓" not in html


def test_local_view_hides_cells_outside_the_window() -> None:
    env = GridWorld.from_yaml()
    observations, _ = env.reset(seed=42)
    html = render_local(observations[0], env.agents[0])
    assert ">A</span>" in html
    assert "hidden" in html
