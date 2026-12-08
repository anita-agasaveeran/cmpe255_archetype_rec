# Training performance visualizations for Part C.

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from archetyperec.evaluation.ranking_metrics import load_run_metrics

def load_training_history(path: str | Path) -> pd.DataFrame:
    # Load training history from a model's metrics.json.
    metrics = load_run_metrics(path)
    history = metrics.get("history")

    if not isinstance(history, list) or not history:
        raise ValueError("Training history is missing or empty")

    frame = pd.DataFrame(history)
    required = {"epoch", "bpr_loss"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing training columns: {sorted(missing)}"
        )

    for column in required:
        frame[column] = pd.to_numeric(
            frame[column], errors="raise"
        )

        if not np.isfinite(frame[column]).all():
            raise ValueError(
                f"Invalid training values in {column}"
            )

    if frame["epoch"].duplicated().any():
        raise ValueError("Duplicate training epochs")

    if (
        (frame["epoch"] <= 0).any()
        or (frame["epoch"] % 1 != 0).any()
    ):
        raise ValueError("Epochs must be positive integers")

    if (frame["bpr_loss"] < 0).any():
        raise ValueError("Training loss cannot be negative")

    return frame.sort_values("epoch").reset_index(drop=True)

def find_best_epoch(
    history: pd.DataFrame,
    metric: str = "ndcg@20",
) -> tuple[int, float]:
    # Return the epoch with the highest validation metric.
    column = f"val_{metric}"

    if column not in history.columns:
        raise ValueError(
            f"Validation metric not found: {column}"
        )

    valid = history[["epoch", column]].dropna().copy()

    if valid.empty:
        raise ValueError("No validation results available")

    valid[column] = pd.to_numeric(
        valid[column], errors="raise"
    )

    if not np.isfinite(valid[column]).all():
        raise ValueError("Invalid validation metric values")

    if not valid[column].between(0, 1).all():
        raise ValueError("Validation metrics must be in [0, 1]")

    valid = valid.sort_values("epoch")
    best = valid.loc[valid[column].idxmax()]

    return int(best["epoch"]), float(best[column])

def save_figure(
    fig,
    output_path: str | Path,
    dpi: int = 300,
) -> Path:
    # Save a figure and release its resources.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout()
        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
    finally: plt.close(fig)
    return output_path

def plot_training_loss(
    history: pd.DataFrame,
    output_path: str | Path,
    dpi: int = 300,
) -> Path:
    # Plot BPR training loss across epochs.
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["bpr_loss"],
        color="#2E8B57",
        marker="o",
        linewidth=2,
        label="BPR training loss",
    )

    ax.set_title(
        "LightGCN Training Loss",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BPR Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    return save_figure(fig, output_path, dpi)

def plot_validation_metrics(
    history: pd.DataFrame,
    output_path: str | Path,
    metric: str = "ndcg",
    ks: tuple[int, ...] = (10, 20, 50),
    dpi: int = 300,
) -> Path:
    # Plot validation metrics at multiple K values.
    sns.set_theme(style="whitegrid")
    series = []

    for k in ks:
        column = f"val_{metric}@{k}"
        if column not in history.columns:
            raise ValueError(
                f"Missing validation metric: {column}"
            )

        valid = history[["epoch", column]].dropna().copy()

        if valid.empty:
            raise ValueError(
                f"No validation results for {column}"
            )

        valid[column] = pd.to_numeric(
            valid[column], errors="raise"
        )

        if not valid[column].between(0, 1).all():
            raise ValueError(
                f"Invalid validation values in {column}"
            )

        series.append((k, column, valid))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("colorblind", len(series))
    label = "nDCG" if metric == "ndcg" else metric.capitalize()

    for (k, column, valid), color in zip(series, colors):
        ax.plot(
            valid["epoch"],
            valid[column],
            marker="o",
            linewidth=2,
            color=color,
            label=f"{label}@{k}",
        )

    ax.set_title(
        f"LightGCN Validation {label}",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.legend()
    ax.grid(alpha=0.3)

    return save_figure(fig, output_path, dpi)

def plot_early_stopping(
    history: pd.DataFrame,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Highlight the best validation epoch and final epoch.
    best_epoch, best_value = find_best_epoch(history, metric)

    column = f"val_{metric}"
    valid = history[["epoch", column]].dropna()
    final_epoch = int(history["epoch"].max())

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        valid["epoch"],
        valid[column],
        color="#3498DB",
        marker="o",
        linewidth=2,
        label="Validation performance",
    )

    ax.axvline(
        best_epoch,
        color="#2E8B57",
        linestyle="--",
        linewidth=2,
        label=f"Best epoch: {best_epoch}",
    )

    ax.axvline(
        final_epoch,
        color="#E67E22",
        linestyle=":",
        linewidth=2,
        label=f"Final epoch: {final_epoch}",
    )

    ax.scatter(
        best_epoch,
        best_value,
        color="#2E8B57",
        s=100,
        zorder=5,
    )

    ax.annotate(
        f"Best score: {best_value:.4f}",
        xy=(best_epoch, best_value),
        xytext=(12, 12),
        textcoords="offset points",
    )

    ax.set_title(
        "LightGCN Best Validation Epoch",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("ndcg", "nDCG"))
    ax.legend()
    ax.grid(alpha=0.3)

    return save_figure(fig, output_path, dpi)

def generate_training_plots(
    metrics_path: str | Path,
    output_dir: str | Path,
    ks: tuple[int, ...] = (10, 20, 50),
    primary_metric: str = "ndcg@20",
    dpi: int = 300,
) -> list[Path]:
    # Generate all Part C training performance figures.
    history = load_training_history(metrics_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_training_loss(
            history,
            output_dir / "training_loss.png",
            dpi=dpi,
        ),
        plot_validation_metrics(
            history,
            output_dir / "validation_ndcg.png",
            metric="ndcg",
            ks=ks,
            dpi=dpi,
        ),
        plot_validation_metrics(
            history,
            output_dir / "validation_recall.png",
            metric="recall",
            ks=ks,
            dpi=dpi,
        ),
        plot_early_stopping(
            history,
            output_dir / "early_stopping.png",
            metric=primary_metric,
            dpi=dpi,
        ),
    ]

    return paths