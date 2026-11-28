"""Live view of the ROSE-MARL grid.

Run from the project root:

    .\\.venv\\Scripts\\python.exe -m streamlit run dashboard/app.py

Buttons call ``GridWorld.step``. The default controller is a shortest-path
demonstrator with access to the global map, so the agents reach the targets.
It is not a trained MAPPO policy. Random actions are available for comparison
and also go through the same environment step.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.grid_view import BOARD_CSS, render_board, render_local
from environment import GridWorld
from environment.grid_world import ACTION_NAMES
from environment.settings import PROJECT_ROOT
from environment.visualize import shortest_path_actions
from evaluation.compare_models import summary_table
from marl.mappo import load_actor, select_actions
from training.train_estimator import load_estimators

import pandas as pd


def _load_policy(method: str, observation_loss: float, seed: int):
    tag = f"loss{int(round(observation_loss * 100)):02d}"
    checkpoint = PROJECT_ROOT / "checkpoints" / "mappo" / f"{method}_{tag}_seed{seed}.pt"
    if not checkpoint.is_file():
        return None
    actor, metadata = load_actor(checkpoint)
    bundle = load_estimators(
        PROJECT_ROOT / "checkpoints" / "estimators",
        tag,
        obs_dim=247,
        latent_dim=16,
    )
    estimator = {
        "raw": bundle.raw,
        "pca": bundle.pca,
        "autoencoder": bundle.autoencoder,
        "gru": bundle.gru,
    }[method]
    estimator.reset(3)
    return actor, estimator, metadata


def _new_episode(seed: int, observation_loss: float = 0.0) -> None:
    env = GridWorld.from_yaml()
    env.set_observation_loss(observation_loss)
    observations, info = env.reset(seed=int(seed))
    st.session_state.env = env
    st.session_state.observations = observations
    st.session_state.info = info
    st.session_state.rewards = np.zeros(env.config.n_agents, dtype=np.float64)
    st.session_state.returns = np.zeros(env.config.n_agents, dtype=np.float64)
    st.session_state.done = False
    st.session_state.actions = [-1 for _ in range(env.config.n_agents)]
    st.session_state.rng = np.random.default_rng(int(seed))
    if "estimator" in st.session_state and st.session_state.estimator is not None:
        st.session_state.estimator.reset(env.config.n_agents)


def _choose_actions(controller: str) -> list[int]:
    env: GridWorld = st.session_state.env
    if controller == "Shortest path":
        return shortest_path_actions(env.get_global_state())
    if controller == "Trained MAPPO":
        actor = st.session_state.actor
        estimator = st.session_state.estimator
        matrix = np.stack([observation.flat for observation in st.session_state.observations])
        previous = np.asarray(st.session_state.actions, dtype=np.int64)
        actions, _, _, _ = select_actions(
            actor,
            estimator,
            matrix,
            previous,
            deterministic=True,
            grid_size=env.config.grid_size,
            radius=env.config.visibility_radius,
        )
        return actions.tolist()
    return st.session_state.rng.integers(0, 5, size=env.config.n_agents).tolist()


def _step_once(controller: str) -> None:
    if st.session_state.done:
        return
    env: GridWorld = st.session_state.env
    actions = _choose_actions(controller)
    observations, rewards, done, info = env.step(actions)
    st.session_state.observations = observations
    st.session_state.rewards = rewards
    st.session_state.returns = st.session_state.returns + rewards
    st.session_state.done = bool(done)
    st.session_state.info = info
    st.session_state.actions = actions


def _status_line() -> str:
    info = st.session_state.info
    names = ACTION_NAMES
    action_text = ", ".join(
        f"{agent.name} {names.get(int(action), 'none')}"
        for agent, action in zip(st.session_state.env.agents, st.session_state.actions)
    )
    returns = ", ".join(f"{value:.0f}" for value in st.session_state.returns)
    state = "running"
    if info["success"]:
        state = "goal reached"
    elif info["truncated"]:
        state = "time limit"
    return (
        f"Step {info['timestep']}  ·  targets {info['targets_completed']}/{info['n_targets']}"
        f"  ·  {state}  ·  actions: {action_text}  ·  return so far: {returns}"
    )


def _draw_metrics(slots: list) -> None:
    info = st.session_state.info
    slots[0].metric("Step", int(info["timestep"]))
    slots[1].metric("Targets", f"{info['targets_completed']}/{info['n_targets']}")
    slots[2].metric("Team return", f"{float(np.sum(st.session_state.returns)):.0f}")
    if info["success"]:
        status = "Success"
    elif info["truncated"]:
        status = "Time limit"
    else:
        status = "In progress"
    slots[3].metric("Status", status)


def _draw(board, local_slots: list) -> None:
    env: GridWorld = st.session_state.env
    board.markdown(render_board(env.get_global_state(), env.agents), unsafe_allow_html=True)
    for slot, agent, observation in zip(local_slots, env.agents, st.session_state.observations):
        slot.markdown(
            f"<div><strong>Agent {agent.name} sees</strong></div>{render_local(observation, agent)}",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="ROSE-MARL", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(BOARD_CSS, unsafe_allow_html=True)
    st.title("ROSE-MARL")
    st.caption(
        "Three agents have to reach the three gold targets. "
        "Dark cells are obstacles. Grey cells in the small maps are outside that agent's view."
    )

    if "env" not in st.session_state:
        _new_episode(42, 0.0)

    policies = sorted((PROJECT_ROOT / "checkpoints" / "mappo").glob("*_seed*.pt"))
    methods = sorted({path.name.split("_loss")[0] for path in policies})
    controls = st.columns([1, 1.3, 1.2, 0.8, 0.8, 1.1])
    seed = controls[0].number_input("Map seed", min_value=0, max_value=10_000, value=42, step=1)
    choices = ["Shortest path", "Random actions"]
    if methods:
        choices.append("Trained MAPPO")
    controller = controls[1].radio("How the agents move", choices, horizontal=True)
    loss_percent = controls[2].selectbox("Observation loss", [0, 20, 40, 60], index=0)
    speed = controls[3].slider("Step delay", min_value=0.05, max_value=0.60, value=0.12, step=0.01)
    reset = controls[4].button("Reset", use_container_width=True)
    run = controls[5].button("Run episode", type="primary", use_container_width=True)
    trained_method = "raw"
    trained_seed = 10
    if controller == "Trained MAPPO":
        pick = st.columns(2)
        trained_method = pick[0].selectbox("Policy", methods)
        trained_seed = pick[1].selectbox("Training seed", [10, 11, 12])
        loaded = _load_policy(trained_method, loss_percent / 100.0, int(trained_seed))
        if loaded is None:
            st.warning("That checkpoint is not saved yet.")
            st.session_state.actor = None
            st.session_state.estimator = None
        else:
            st.session_state.actor, st.session_state.estimator, _ = loaded
    st.caption(
        "Shortest path can see the whole map and is not learned. "
        "Trained MAPPO uses only the dropped local view, or the 16-dimensional estimate of that view. "
        "The reported experiment uses evaluation seeds 100, 101 and 102."
    )

    if reset:
        _new_episode(int(seed), loss_percent / 100.0)
    elif run:
        _new_episode(int(seed), loss_percent / 100.0)

    metric_slots = [column.empty() for column in st.columns(4)]
    st.markdown(
        '<p class="legend">★ open target &nbsp;&nbsp; ✓ visited target &nbsp;&nbsp; '
        "red A, blue B, green C &nbsp;&nbsp; black obstacle</p>",
        unsafe_allow_html=True,
    )
    board = st.empty()
    st.subheader("What each agent can see")
    local_slots = [column.empty() for column in st.columns(3)]
    status = st.empty()

    if run and controller == "Trained MAPPO" and st.session_state.get("actor") is None:
        st.error("Select a saved MAPPO checkpoint before running that controller.")
    elif run:
        guard = 0
        while not st.session_state.done and guard < st.session_state.env.config.max_steps:
            _step_once(controller)
            _draw_metrics(metric_slots)
            _draw(board, local_slots)
            status.markdown(f"`{_status_line()}`")
            time.sleep(float(speed))
            guard += 1

    _draw_metrics(metric_slots)
    _draw(board, local_slots)
    status.markdown(f"`{_status_line()}`")
    if st.session_state.info["success"]:
        st.success("All targets reached. Reset the map to run another episode.")
    elif st.session_state.info["truncated"]:
        st.warning("The step limit was reached before every target was visited.")

    summary_path = PROJECT_ROOT / "results" / "summary.csv"
    st.subheader("Measured results")
    if summary_path.is_file():
        st.dataframe(summary_table(pd.read_csv(PROJECT_ROOT / "results" / "metrics.csv")), hide_index=True)
        images = st.columns(2)
        for column, name in zip(images, ("return_comparison.png", "success_comparison.png")):
            picture = PROJECT_ROOT / "results" / name
            if picture.is_file():
                column.image(str(picture))
    else:
        st.info("No experiment table yet. Results appear after train.py finishes.")


if __name__ == "__main__":
    main()
