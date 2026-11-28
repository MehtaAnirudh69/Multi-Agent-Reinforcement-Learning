"""Plots and the mean/std table from ``results/metrics.csv``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["method", "observation_loss"], as_index=False)
        .agg(
            mean_return=("mean_return", "mean"),
            std_return=("mean_return", "std"),
            mean_success=("success_rate", "mean"),
            std_success=("success_rate", "std"),
            mean_length=("mean_length", "mean"),
            mean_collision=("collision_rate", "mean"),
            estimation_mse=("estimation_mse", "mean"),
            latent_dim=("latent_dim", "mean"),
            encode_ms=("encode_ms", "mean"),
        )
        .fillna(0.0)
    )
    return grouped


def write_plots(frame: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary = summary_table(frame)
    summary.to_csv(directory / "summary.csv", index=False)
    learned = summary[summary["method"].isin(["raw", "pca", "autoencoder", "gru"])]
    _bars(
        learned,
        "mean_return",
        "std_return",
        "Mean episode return",
        directory / "return_comparison.png",
    )
    _bars(
        learned,
        "mean_success",
        "std_success",
        "Success rate",
        directory / "success_comparison.png",
    )
    error = summary[summary["method"].isin(["raw", "pca", "autoencoder", "gru"])]
    _bars(error, "estimation_mse", None, "Clean-window mean squared error", directory / "estimation_error.png")
    curves_path = directory / "training_curves.csv"
    if curves_path.is_file():
        curves = pd.read_csv(curves_path)
        _curves(curves, directory / "training_curves.png")


def _bars(frame: pd.DataFrame, value: str, error: str | None, ylabel: str, path: Path) -> None:
    if frame.empty:
        return
    methods = list(dict.fromkeys(frame["method"]))
    losses = sorted(frame["observation_loss"].unique())
    figure, axis = plt.subplots(figsize=(8, 4.5))
    width = 0.18
    for index, method in enumerate(methods):
        subset = frame[frame["method"] == method].set_index("observation_loss").reindex(losses)
        positions = [item + (index - len(methods) / 2) * width for item in range(len(losses))]
        yerr = None if error is None else subset[error].fillna(0.0).to_numpy()
        axis.bar(positions, subset[value].to_numpy(), width=width, label=method, yerr=yerr, capsize=3)
    axis.set_xticks(range(len(losses)))
    axis.set_xticklabels([f"{int(loss * 100)}%" for loss in losses])
    axis.set_xlabel("Observation loss")
    axis.set_ylabel(ylabel)
    axis.legend()
    axis.set_title(ylabel)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _curves(curves: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    zero = curves[curves["observation_loss"] == 0]
    if zero.empty:
        zero = curves
    for method, subset in zero.groupby("method"):
        grouped = subset.groupby("update")["mean_episode_return"].mean()
        axis.plot(grouped.index, grouped.to_numpy(), label=str(method))
    axis.set_xlabel("PPO update")
    axis.set_ylabel("Mean return during training")
    axis.set_title("Training return at 0% observation loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
