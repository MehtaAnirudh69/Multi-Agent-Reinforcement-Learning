"""Run the four MAPPO configurations and write the result tables.

Held-out evaluation uses ``eval_seeds`` only. Estimators are fit on
``train_seeds``. MAPPO itself is optimized on ``mappo_seeds``. Random and
shortest-path rows are references: the shortest-path row can see the global
map and is not a learned policy.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from environment import GridWorld
from environment.settings import PROJECT_ROOT, load_yaml
from environment.visualize import shortest_path_actions
from evaluation.compare_models import write_plots
from evaluation.metrics import (
    _run_episode_from_current,
    clean_window_error,
    evaluate_mappo,
    summarize,
)
from marl.mappo import MAPPOConfig, load_actor
from training.train_estimator import collect_dataset, fit_estimators, load_estimators, save_estimators
from training.train_mappo import train_mappo

import numpy as np


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return value


def make_env(observation_loss: float, max_steps: int) -> GridWorld:
    env = GridWorld.from_yaml()
    env.config = replace(env.config, max_steps=max_steps)
    env.set_observation_loss(observation_loss)
    return env


def evaluate_reference(kind: str, observation_loss: float, seeds: list[int], episodes: int, max_steps: int, rng_seed: int):
    env = make_env(observation_loss, max_steps)
    rng = np.random.default_rng(rng_seed)

    def choose(observations, previous):
        del observations, previous
        if kind == "random":
            return rng.integers(0, 5, size=env.config.n_agents)
        return np.asarray(shortest_path_actions(env.get_global_state()), dtype=np.int64)

    records = []
    for seed in seeds:
        for episode in range(episodes):
            if episode == 0:
                env.reset(seed=int(seed))
            else:
                env.reset()
            records.append(_run_episode_from_current(env, choose))
    return summarize(records)


def run_experiment() -> pd.DataFrame:
    raw = load_yaml()
    experiment = _section(raw, "experiment")
    mappo_raw = _section(raw, "mappo")
    estimation = _section(raw, "estimation")
    config = MAPPOConfig(
        learning_rate=float(mappo_raw.get("learning_rate", 3e-4)),
        gamma=float(mappo_raw.get("gamma", 0.99)),
        gae_lambda=float(mappo_raw.get("gae_lambda", 0.95)),
        clip_eps=float(mappo_raw.get("clip_eps", 0.2)),
        entropy_coef=float(mappo_raw.get("entropy_coef", 0.01)),
        entropy_coef_final=float(mappo_raw.get("entropy_coef_final", 0.001)),
        value_coef=float(mappo_raw.get("value_coef", 0.5)),
        epochs=int(mappo_raw.get("epochs", 3)),
        rollout_length=int(mappo_raw.get("rollout_length", 128)),
        updates=int(mappo_raw.get("updates", 20)),
        minibatch_size=int(mappo_raw.get("minibatch_size", 256)),
        hidden_size=int(mappo_raw.get("hidden_size", 64)),
        reward_scale=float(mappo_raw.get("reward_scale", 0.01)),
    )
    losses = [float(value) for value in experiment["observation_loss_levels"]]
    train_seeds = [int(value) for value in experiment["train_seeds"]]
    mappo_seeds = [int(value) for value in experiment.get("mappo_seeds", [10, 11, 12])]
    eval_seeds = [int(value) for value in experiment["eval_seeds"]]
    latent_dim = int(experiment.get("latent_dim", 16))
    hidden_size = int(estimation.get("gru", {}).get("hidden_size", 64))
    horizon = int(experiment.get("sequence_horizon", 16))
    estimator_episodes = int(experiment.get("estimator_episodes", 6))
    episodes_per_eval_seed = int(experiment.get("episodes_per_eval_seed", 3))
    max_steps = int(experiment.get("max_episode_steps", 80))

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    estimator_dir = checkpoint_dir / "estimators"
    policy_dir = checkpoint_dir / "mappo"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    curves: list[dict] = []
    probe = make_env(0.0, max_steps)
    probe.reset(seed=0)
    obs_dim = probe.get_local_observation(0).feature_dim

    methods = ("raw", "pca", "autoencoder", "gru")
    for loss in losses:
        tag = f"loss{int(round(loss * 100)):02d}"
        gru_path = estimator_dir / f"gru_{tag}.pt"
        if gru_path.is_file():
            print(f"Loading estimators for observation loss {loss:.0%}", flush=True)
            bundle = load_estimators(estimator_dir, tag, obs_dim, latent_dim)
        else:
            print(f"Fitting estimators for observation loss {loss:.0%}", flush=True)
            dataset = collect_dataset(
                observation_loss=loss,
                seeds=train_seeds,
                episodes_per_seed=estimator_episodes,
                horizon=horizon,
                max_steps=max_steps,
                seed=1000 + int(loss * 100),
            )
            bundle = fit_estimators(dataset, latent_dim, hidden_size, seed=0)
            save_estimators(bundle, estimator_dir, tag)
        estimators = {
            "raw": bundle.raw,
            "pca": bundle.pca,
            "autoencoder": bundle.autoencoder,
            "gru": bundle.gru,
        }
        for method in methods:
            error, latency = clean_window_error(
                estimators[method],
                loss,
                eval_seeds,
                episodes_per_seed=1,
            )
            for seed in mappo_seeds:
                checkpoint = policy_dir / f"{method}_{tag}_seed{seed}.pt"
                print(f"MAPPO {method} loss={loss:.0%} seed={seed}", flush=True)
                if not checkpoint.is_file():
                    curve = train_mappo(
                        estimators[method],
                        loss,
                        seed,
                        config,
                        checkpoint,
                        method,
                    )
                    for point in curve:
                        point["run"] = f"{method}_{tag}_seed{seed}"
                    curves.extend(curve)
                    pd.DataFrame(curves).to_csv(results_dir / "training_curves.csv", index=False)
                actor, _ = load_actor(checkpoint)
                summary = evaluate_mappo(
                    make_env(loss, max_steps),
                    actor,
                    estimators[method],
                    eval_seeds,
                    episodes_per_eval_seed,
                )
                rows.append(
                    {
                        "method": method,
                        "trained": True,
                        "observation_loss": loss,
                        "seed": seed,
                        "mean_return": summary.mean_return,
                        "success_rate": summary.success_rate,
                        "mean_length": summary.mean_length,
                        "collision_rate": summary.collision_rate,
                        "estimation_mse": error,
                        "latent_dim": estimators[method].latent_dim,
                        "encode_ms": latency,
                        "eval_episodes": summary.episodes,
                        "pca_explained_variance": bundle.pca_explained_variance,
                    }
                )
                pd.DataFrame(rows).to_csv(results_dir / "metrics.csv", index=False)
        for kind in ("random", "shortest_path"):
            summary = evaluate_reference(kind, loss, eval_seeds, episodes_per_eval_seed, max_steps, rng_seed=7)
            rows.append(
                {
                    "method": kind,
                    "trained": False,
                    "observation_loss": loss,
                    "seed": -1,
                    "mean_return": summary.mean_return,
                    "success_rate": summary.success_rate,
                    "mean_length": summary.mean_length,
                    "collision_rate": summary.collision_rate,
                    "estimation_mse": float("nan"),
                    "latent_dim": obs_dim if kind == "random" else obs_dim,
                    "encode_ms": float("nan"),
                    "eval_episodes": summary.episodes,
                    "pca_explained_variance": float("nan"),
                }
            )
            pd.DataFrame(rows).to_csv(results_dir / "metrics.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "metrics.csv", index=False)
    write_plots(frame, results_dir)
    print(f"Wrote {results_dir / 'metrics.csv'}", flush=True)
    return frame
