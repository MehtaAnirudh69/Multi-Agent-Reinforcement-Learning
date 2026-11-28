"""Collect local windows and fit the three estimators.

The clean window is recorded before dropout and is used only as a training
label or as an error target. Rollout actions are a mix of random moves and
the shortest-path demonstrator so the data contains both collisions and
progress toward targets. The demonstrator is not a label for the actor.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

import numpy as np

from environment import GridWorld
from environment.observations import all_local_observations, apply_observation_loss
from environment.visualize import shortest_path_actions
from estimation.autoencoder import AutoencoderEstimator
from estimation.belief_state import visible_target_labels
from estimation.gru_estimator import GRUEstimator
from estimation.pca_estimator import PCAEstimator
from estimation.raw_estimator import RawEstimator


@dataclass
class EstimatorBundle:
    raw: RawEstimator
    pca: PCAEstimator
    autoencoder: AutoencoderEstimator
    gru: GRUEstimator
    obs_dim: int
    pca_explained_variance: float
    autoencoder_loss: float
    gru_loss: float


def _windows(rows: list[np.ndarray], horizon: int) -> list[np.ndarray]:
    if len(rows) < horizon:
        return []
    stacked = np.stack(rows, axis=0)
    return [stacked[start : start + horizon] for start in range(0, len(rows) - horizon + 1, horizon)]


def collect_dataset(
    observation_loss: float,
    seeds: list[int],
    episodes_per_seed: int,
    horizon: int,
    max_steps: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build training arrays. ``reset(seed)`` is called only with ``seeds``."""
    rng = np.random.default_rng(seed)
    dropped_rows: list[np.ndarray] = []
    clean_rows: list[np.ndarray] = []
    sequence_dropped: list[np.ndarray] = []
    sequence_clean: list[np.ndarray] = []
    sequence_actions: list[np.ndarray] = []
    sequence_open: list[np.ndarray] = []
    sequence_mask: list[np.ndarray] = []

    for map_seed in seeds:
        for episode in range(episodes_per_seed):
            env = GridWorld.from_yaml()
            env.config = replace(env.config, max_steps=max_steps)
            env.set_observation_loss(0.0)
            env.reset(seed=int(map_seed) + episode * 17)
            per_agent: list[dict[str, list]] = [
                {"dropped": [], "clean": [], "action": [], "open": [], "mask": []}
                for _ in range(env.config.n_agents)
            ]
            previous = np.zeros(env.config.n_agents, dtype=np.int64)
            done = False
            while not done:
                clean = all_local_observations(env.state, env.config.visibility_radius)
                if observation_loss > 0:
                    dropped = [
                        apply_observation_loss(observation, observation_loss, rng) for observation in clean
                    ]
                else:
                    dropped = clean
                state = env.get_global_state()
                for index in range(env.config.n_agents):
                    open_bits, mask = visible_target_labels(
                        state.agent_positions[index],
                        state.target_positions,
                        state.target_completed,
                        env.config.visibility_radius,
                    )
                    per_agent[index]["dropped"].append(dropped[index].flat.copy())
                    per_agent[index]["clean"].append(clean[index].flat.copy())
                    per_agent[index]["action"].append(int(previous[index]))
                    per_agent[index]["open"].append(open_bits)
                    per_agent[index]["mask"].append(mask)
                    dropped_rows.append(dropped[index].flat.copy())
                    clean_rows.append(clean[index].flat.copy())
                if rng.random() < 0.5:
                    actions = np.asarray(shortest_path_actions(state), dtype=np.int64)
                else:
                    actions = rng.integers(0, 5, size=env.config.n_agents)
                _, _, done, _ = env.step(actions.tolist())
                previous = actions
            for agent_rows in per_agent:
                for window_dropped, window_clean, window_action, window_open, window_mask in zip(
                    _windows(agent_rows["dropped"], horizon),
                    _windows(agent_rows["clean"], horizon),
                    _windows(agent_rows["action"], horizon),
                    _windows(agent_rows["open"], horizon),
                    _windows(agent_rows["mask"], horizon),
                ):
                    sequence_dropped.append(window_dropped)
                    sequence_clean.append(window_clean)
                    sequence_actions.append(window_action.astype(np.int64))
                    sequence_open.append(window_open)
                    sequence_mask.append(window_mask)

    if not sequence_dropped:
        raise RuntimeError("No full observation windows were collected. Increase episode length.")
    return {
        "dropped": np.stack(dropped_rows).astype(np.float32),
        "clean": np.stack(clean_rows).astype(np.float32),
        "seq_dropped": np.stack(sequence_dropped).astype(np.float32),
        "seq_clean": np.stack(sequence_clean).astype(np.float32),
        "seq_actions": np.stack(sequence_actions).astype(np.int64),
        "seq_open": np.stack(sequence_open).astype(np.float32),
        "seq_mask": np.stack(sequence_mask).astype(np.float32),
    }


def fit_estimators(
    dataset: dict[str, np.ndarray],
    latent_dim: int,
    hidden_size: int,
    seed: int,
) -> EstimatorBundle:
    pca = PCAEstimator.fit(dataset["clean"], latent_dim)
    autoencoder, ae_losses = AutoencoderEstimator.train_model(
        dataset["dropped"],
        dataset["clean"],
        latent_dim=latent_dim,
        epochs=8,
        batch_size=256,
        seed=seed,
    )
    gru, gru_losses = GRUEstimator.train_model(
        dataset["seq_dropped"],
        dataset["seq_clean"],
        dataset["seq_actions"],
        dataset["seq_open"],
        dataset["seq_mask"],
        latent_dim=latent_dim,
        hidden_size=hidden_size,
        epochs=6,
        batch_size=32,
        seed=seed,
    )
    explained = float(np.sum(pca.model.explained_variance_ratio_))
    return EstimatorBundle(
        raw=RawEstimator(int(dataset["dropped"].shape[1])),
        pca=pca,
        autoencoder=autoencoder,
        gru=gru,
        obs_dim=int(dataset["dropped"].shape[1]),
        pca_explained_variance=explained,
        autoencoder_loss=float(ae_losses[-1]),
        gru_loss=float(gru_losses[-1]),
    )


def save_estimators(bundle: EstimatorBundle, directory: Path, tag: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bundle.pca.save(directory / f"pca_{tag}.joblib")
    bundle.autoencoder.save(directory / f"autoencoder_{tag}.pt")
    bundle.gru.save(directory / f"gru_{tag}.pt")


def load_estimators(directory: Path, tag: str, obs_dim: int, latent_dim: int) -> EstimatorBundle:
    pca = PCAEstimator.load(directory / f"pca_{tag}.joblib")
    autoencoder = AutoencoderEstimator.load(
        directory / f"autoencoder_{tag}.pt",
        obs_dim=obs_dim,
        latent_dim=latent_dim,
    )
    gru = GRUEstimator.load(directory / f"gru_{tag}.pt")
    return EstimatorBundle(
        raw=RawEstimator(obs_dim),
        pca=pca,
        autoencoder=autoencoder,
        gru=gru,
        obs_dim=obs_dim,
        pca_explained_variance=float(np.sum(pca.model.explained_variance_ratio_)),
        autoencoder_loss=float("nan"),
        gru_loss=float("nan"),
    )
