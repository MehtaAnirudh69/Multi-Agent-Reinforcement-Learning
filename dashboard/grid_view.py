"""HTML grid for the Streamlit dashboard.

The markup is built from the environment state. It does not invent positions.
"""

from __future__ import annotations

from html import escape

from agents.agent import Agent
from environment.global_state import GlobalState
from environment.observations import (
    CHANNEL_OBSTACLE,
    CHANNEL_SELF,
    CHANNEL_TARGET,
    CHANNEL_TEAMMATE,
    CHANNEL_VISIBLE,
    AgentObservation,
)


def _cell(classes: list[str], content: str) -> str:
    class_names = " ".join(classes)
    return f'<div class="{class_names}">{content}</div>'


def render_board(state: GlobalState, agents: tuple[Agent, ...]) -> str:
    """Return one CSS grid of the full environment."""
    agent_at = {
        (int(position[0]), int(position[1])): agent
        for agent, position in zip(agents, state.agent_positions)
    }
    target_at = {
        (int(position[0]), int(position[1])): bool(done)
        for position, done in zip(state.target_positions, state.target_completed)
    }
    cells: list[str] = []
    for row in range(state.grid_size):
        for col in range(state.grid_size):
            classes = ["cell"]
            content = ""
            if bool(state.obstacle_mask[row, col]):
                classes.append("obstacle")
            if (row, col) in target_at:
                classes.append("target-done" if target_at[(row, col)] else "target")
                if (row, col) not in agent_at:
                    content = "✓" if target_at[(row, col)] else "★"
            agent = agent_at.get((row, col))
            if agent is not None:
                classes.append("agent-cell")
                content = (
                    f'<span class="token" style="background:{escape(agent.colour)}">'
                    f"{escape(agent.name)}</span>"
                )
            cells.append(_cell(classes, content))
    columns = state.grid_size
    return (
        f'<div class="board" style="grid-template-columns: repeat({columns}, 34px);">'
        + "".join(cells)
        + "</div>"
    )


def render_local(observation: AgentObservation, agent: Agent) -> str:
    """Return the agent's own window. Unseen cells stay blank and grey."""
    grid = observation.local_grid
    side = int(grid.shape[-1])
    cells: list[str] = []
    for row in range(side):
        for col in range(side):
            visible = float(grid[CHANNEL_VISIBLE, row, col]) > 0.5
            classes = ["cell", "local-cell"]
            content = ""
            if not visible:
                classes.append("hidden")
            else:
                if float(grid[CHANNEL_OBSTACLE, row, col]) > 0.5:
                    classes.append("obstacle")
                if float(grid[CHANNEL_TARGET, row, col]) > 0.5:
                    classes.append("target")
                    content = "★"
                if float(grid[CHANNEL_TEAMMATE, row, col]) > 0.5:
                    content = '<span class="token teammate">?</span>'
                if float(grid[CHANNEL_SELF, row, col]) > 0.5:
                    classes.append("agent-cell")
                    content = (
                        f'<span class="token" style="background:{escape(agent.colour)}">'
                        f"{escape(agent.name)}</span>"
                    )
            cells.append(_cell(classes, content))
    return (
        f'<div class="board local-board" style="grid-template-columns: repeat({side}, 22px);">'
        + "".join(cells)
        + "</div>"
    )


BOARD_CSS = """
<style>
.board {
  display: grid;
  gap: 2px;
  width: fit-content;
  background: #e6e8ee;
  padding: 6px;
  border-radius: 10px;
}
.cell {
  width: 34px;
  height: 34px;
  background: #f7f8fb;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 16px;
  color: #f9a825;
}
.local-cell { width: 22px; height: 22px; font-size: 12px; }
.obstacle { background: #2b2d42; }
.target { background: #fff4d6; }
.target-done { background: #eceff3; color: #8d99ae; }
.hidden { background: #c5c9d6; }
.token {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  color: white;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 12px;
  font-weight: 700;
}
.local-cell .token { width: 16px; height: 16px; font-size: 10px; }
.teammate { background: #6c757d; }
.legend { color: #4b5163; font-size: 0.92rem; margin: 0.2rem 0 0.8rem 0; }
</style>
"""
