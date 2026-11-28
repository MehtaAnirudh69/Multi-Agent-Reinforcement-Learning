"""Draw a short rollout of the Phase 1 grid-world.

The demonstrator searches the full map for a shortest path. That makes the
figure easy to follow: agents walk around obstacles toward targets. It is
not a learned policy, and a decentralized actor will not be given this map.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from environment.global_state import GlobalState
from environment.grid_world import ACTION_DELTAS, GridWorld
from environment.settings import PROJECT_ROOT

# Inverse of ACTION_DELTAS, excluding stay. Used to label the first BFS step.
_STEP_TO_ACTION = {delta: action for action, delta in ACTION_DELTAS.items() if action != 0}


def _nearest_target_action(
    state: GlobalState,
    origin: tuple[int, int],
    targets: list[tuple[int, int]],
    blocked: set[tuple[int, int]],
) -> int:
    """Return the first action on a shortest free path from ``origin`` to a target.

    Breadth-first search is optimal on this unweighted grid. ``blocked``
    contains obstacles, other agents and cells already claimed this step.
    """
    if origin in targets or not targets:
        return 0
    queue: list[tuple[int, int]] = [origin]
    parent: dict[tuple[int, int], tuple[int, int]] = {origin: origin}
    head = 0
    found: tuple[int, int] | None = None
    while head < len(queue):
        row, col = queue[head]
        head += 1
        if (row, col) in targets and (row, col) != origin:
            found = (row, col)
            break
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (row + d_row, col + d_col)
            if nxt in parent:
                continue
            if not (0 <= nxt[0] < state.grid_size and 0 <= nxt[1] < state.grid_size):
                continue
            if nxt in blocked and nxt not in targets:
                continue
            parent[nxt] = (row, col)
            queue.append(nxt)
    if found is None:
        return 0
    step = found
    while parent[step] != origin:
        step = parent[step]
    return _STEP_TO_ACTION[(step[0] - origin[0], step[1] - origin[1])]


def shortest_path_actions(state: GlobalState) -> list[int]:
    """Joint action that walks each agent one cell along a globally planned path.

    Agent A is planned first. Its destination is then reserved so B and C
    do not select the same cell. This reads the global state on purpose.
    """
    targets = [
        (int(pos[0]), int(pos[1]))
        for pos, done in zip(state.target_positions, state.target_completed)
        if not bool(done)
    ]
    obstacles = {tuple(map(int, pair)) for pair in np.argwhere(state.obstacle_mask)}
    positions = [tuple(map(int, pair)) for pair in state.agent_positions]
    claimed: set[tuple[int, int]] = set()
    actions: list[int] = []
    for index, origin in enumerate(positions):
        others = {cell for cell_index, cell in enumerate(positions) if cell_index != index}
        blocked = obstacles | others | claimed
        action = _nearest_target_action(state, origin, targets, blocked)
        d_row, d_col = ACTION_DELTAS[action]
        claimed.add((origin[0] + d_row, origin[1] + d_col))
        actions.append(action)
    return actions


def draw_state(ax: plt.Axes, state: GlobalState, letters: list[str], colours: list[str], title: str) -> None:
    """Draw obstacles, targets and agents on one axes."""
    size = state.grid_size
    canvas = np.ones((size, size, 3), dtype=float)
    canvas[state.obstacle_mask] = (0.15, 0.15, 0.18)
    ax.imshow(canvas, origin="upper", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color="#d5d5d5", linewidth=0.4)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)

    for index, (row, col) in enumerate(state.target_positions):
        done = bool(state.target_completed[index])
        ax.scatter(
            int(col),
            int(row),
            marker="x" if done else "*",
            s=90,
            c="#9e9e9e" if done else "#f9a825",
            zorder=3,
        )
    for letter, colour, (row, col) in zip(letters, colours, state.agent_positions):
        ax.scatter(
            int(col),
            int(row),
            s=160,
            c=colour,
            zorder=4,
            edgecolors="white",
            linewidths=0.7,
        )
        ax.text(
            int(col),
            int(row),
            letter,
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            zorder=5,
        )
    completed = int(np.sum(state.target_completed))
    ax.set_title(f"{title}\n{completed}/{state.n_targets} targets", fontsize=9)


def save_rollout_figure(
    path: Path,
    seed: int = 42,
    n_frames: int = 4,
    frame_stride: int = 8,
) -> list[str]:
    """Run a greedy demonstration and save a multi-panel PNG.

    Returns the ASCII renderings printed for the saved frames.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be at least 1.")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1.")

    env = GridWorld.from_yaml()
    env.reset(seed=seed)
    letters = [agent.name for agent in env.agents]
    colours = [agent.colour for agent in env.agents]
    frames: list[tuple[GlobalState, str]] = [(env.get_global_state(), "start")]
    ascii_frames = [env.render_ascii()]
    done = False
    step_index = 0
    while len(frames) < n_frames and not done:
        for _ in range(frame_stride):
            if done:
                break
            actions = shortest_path_actions(env.get_global_state())
            _, _, done, _ = env.step(actions)
            step_index += 1
        frames.append((env.get_global_state(), f"after {step_index} steps"))
        ascii_frames.append(env.render_ascii())

    columns = len(frames)
    figure, axes = plt.subplots(1, columns, figsize=(3.6 * columns, 4.6), squeeze=False)
    for axis, (state, title) in zip(axes[0], frames):
        draw_state(axis, state, letters, colours, title)
    figure.suptitle(
        "ROSE-MARL Phase 1    red A, blue B, green C, gold stars = targets, dark cells = obstacles",
        fontsize=11,
        y=0.98,
    )
    figure.text(
        0.5,
        0.02,
        "Paths come from a shortest-path demonstrator that can see the whole map. Learned actors will not have that access.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return ascii_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a Phase 1 grid-world rollout figure.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "phase1_rollout.png",
    )
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    ascii_frames = save_rollout_figure(
        path=args.output,
        seed=args.seed,
        n_frames=args.frames,
        frame_stride=args.stride,
    )
    print(f"Saved rollout figure to {args.output}")
    print()
    print(ascii_frames[0])
    print()
    print(ascii_frames[-1])


if __name__ == "__main__":
    main()
