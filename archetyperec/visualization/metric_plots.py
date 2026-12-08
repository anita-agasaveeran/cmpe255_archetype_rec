# Model comparison visualizations for Part C.

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from archetyperec.evaluation.ranking_metrics import (
    DEFAULT_MODELS,
    DEFAULT_K_VALUES,
    DEFAULT_METRICS,
    load_model_comparison,
    comparison_to_long,
    validate_comparison,
)

from archetyperec.evaluation.statistical_tests import (
    summarize_confidence_intervals,
)

from archetyperec.visualization.training_plots import save_figure

# ============================================================
# MODEL AND METRIC CONFIGURATION
# ============================================================
MODEL_LABELS = {
    "popularity": "Popularity",
    "itemknn": "Item-kNN",
    "svd": "PureSVD",
    "lightgcn": "LightGCN",
}

MODEL_COLORS = {
    "popularity": "#7F8C8D",
    "itemknn": "#3498DB",
    "svd": "#E67E22",
    "lightgcn": "#2E8B57",
}

METRIC_LABELS = {
    "recall": "Recall",
    "precision": "Precision",
    "hit": "Hit Rate",
    "ndcg": "nDCG",
}

METRIC_FILENAMES = {
    "recall": "recall_comparison.png",
    "precision": "precision_comparison.png",
    "hit": "hit_rate_comparison.png",
    "ndcg": "ndcg_comparison.png",
}

# ============================================================
# MODEL COMPARISON DATA PREPARATION
# ============================================================
def prepare_comparison_data(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> pd.DataFrame:
    # Prepare aggregate evaluation results for plotting.
    result = comparison_to_long(
        frame,
        ks=ks,
        metrics=metrics,
    )

    result["model_label"] = result["model"].map(MODEL_LABELS)

    if result["model_label"].isna().any():
        raise ValueError("Unknown recommendation model")

    validate_comparison(
        frame,
        ks=ks,
        metrics=metrics,
        models=DEFAULT_MODELS,
    )

    return result

# ============================================================
# AGGREGATE MODEL COMPARISON VISUALIZATIONS
# ============================================================
def plot_metric_comparison(
    frame: pd.DataFrame,
    metric: str,
    output_path: str | Path,
    ks=DEFAULT_K_VALUES,
    dpi: int = 300,
) -> Path:
    # Compare one ranking metric across models and K values.
    if metric not in METRIC_LABELS:
        raise ValueError(f"Unsupported metric: {metric}")

    data = prepare_comparison_data(
        frame,
        ks=ks,
        metrics=(metric,),
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    labels = [
        MODEL_LABELS[model]
        for model in DEFAULT_MODELS
    ]

    palette = {
        MODEL_LABELS[model]: MODEL_COLORS[model]
        for model in DEFAULT_MODELS
    }

    sns.barplot(
        data=data,
        x="k",
        y="value",
        hue="model_label",
        hue_order=labels,
        order=list(ks),
        palette=palette,
        errorbar=None,
        ax=ax,
    )

    label = METRIC_LABELS[metric]
    ax.set_title(
        f"Model Comparison: {label}",
        fontsize=15,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Recommendations (K)")
    ax.set_ylabel(label)
    ax.legend(
        title="Recommendation Model",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            fontsize=8,
            padding=3,
        )

    maximum = float(data["value"].max())
    ax.set_ylim(
        0,
        max(0.05, maximum * 1.18),
    )

    ax.grid(axis="y", alpha=0.3)

    return save_figure(fig, output_path, dpi)

def plot_metrics_vs_k(
    frame: pd.DataFrame,
    output_path: str | Path,
    ks=DEFAULT_K_VALUES,
    dpi: int = 300,
) -> Path:
    # Plot ranking metric trends across recommendation sizes.
    data = prepare_comparison_data(
        frame,
        ks=ks,
    )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )

    for ax, metric in zip(axes.flat, DEFAULT_METRICS):
        metric_data = data.loc[
            data["metric"] == metric
        ]

        for model in DEFAULT_MODELS:
            model_data = metric_data.loc[
                metric_data["model"] == model
            ].sort_values("k")

            ax.plot(
                model_data["k"],
                model_data["value"],
                marker="o",
                linewidth=2,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )

        ax.set_title(
            METRIC_LABELS[metric],
            fontweight="bold",
        )

        ax.set_xlabel("K")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_xticks(list(ks))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
    )

    fig.suptitle(
        "Recommendation Performance Across K Values",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )

    # Reserve space for the shared title and legend.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig.tight_layout(
            rect=(0, 0, 1, 0.88),
        )

        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )

    finally: plt.close(fig)
    return output_path

def generate_model_comparison_plots(
    comparison_path: str | Path,
    output_dir: str | Path,
    ks=DEFAULT_K_VALUES,
    dpi: int = 300,
) -> list[Path]:
    # Generate all aggregate model comparison figures.
    frame = load_model_comparison(
        comparison_path,
        ks=ks,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for metric in DEFAULT_METRICS:
        path = plot_metric_comparison(
            frame=frame,
            metric=metric,
            output_path=output_dir / METRIC_FILENAMES[metric],
            ks=ks,
            dpi=dpi,
        )

        paths.append(path)

    paths.append(
        plot_metrics_vs_k(
            frame=frame,
            output_path=output_dir / "metrics_vs_k.png",
            ks=ks,
            dpi=dpi,
        )
    )

    return paths

# ============================================================
# CONFIDENCE INTERVAL DATA VALIDATION
# ============================================================
def prepare_confidence_interval_data(
    summary: pd.DataFrame,
    metric: str,
    ks=DEFAULT_K_VALUES,
) -> pd.DataFrame:
    # Validate confidence interval results before plotting.
    if metric not in METRIC_LABELS:
        raise ValueError(f"Unsupported metric: {metric}")

    required = {
        "model",
        "metric",
        "k",
        "mean",
        "ci_lower",
        "ci_upper",
        "confidence_level",
    }

    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            f"Missing confidence interval columns: {sorted(missing)}"
        )

    data = summary.copy()
    data["k"] = pd.to_numeric(
        data["k"],
        errors="raise",
    )

    data = data.loc[
        (data["metric"] == metric)
        & (data["k"].isin(ks))
    ].copy()

    if data.empty:
        raise ValueError("Confidence interval data is empty")

    if data.duplicated(["model", "k"]).any():
        raise ValueError("Duplicate model and K combinations")

    expected = {
        (model, k)
        for model in DEFAULT_MODELS
        for k in ks
    }

    actual = set(
        zip(data["model"], data["k"])
    )

    if actual != expected:
        raise ValueError(
            "Incomplete or unexpected confidence interval data"
        )

    columns = [
        "mean",
        "ci_lower",
        "ci_upper",
    ]

    data[columns] = data[columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    values = data[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite confidence interval values"
        )

    if ((values < 0) | (values > 1)).any():
        raise ValueError(
            "Confidence interval values must be in [0, 1]"
        )

    if (data["ci_lower"] > data["ci_upper"]).any():
        raise ValueError(
            "Invalid confidence interval bounds"
        )

    data["confidence_level"] = pd.to_numeric(
        data["confidence_level"],
        errors="raise",
    )

    levels = data["confidence_level"].unique()

    if (
        len(levels) != 1
        or not np.isfinite(levels).all()
        or not 0 < levels[0] < 1
    ):
        raise ValueError(
            "Inconsistent or invalid confidence levels"
        )

    return data

# ============================================================
# CONFIDENCE INTERVAL VISUALIZATIONS
# ============================================================
def plot_metric_confidence_intervals(
    summary: pd.DataFrame,
    metric: str,
    output_path: str | Path,
    ks=DEFAULT_K_VALUES,
    dpi: int = 300,
) -> Path:
    # Plot model performance with bootstrap confidence intervals.
    data = prepare_confidence_interval_data(
        summary=summary,
        metric=metric,
        ks=ks,
    )

    confidence_pct = (
        float(data["confidence_level"].iloc[0]) * 100
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(ks))
    width = 0.18

    for index, model in enumerate(DEFAULT_MODELS):
        model_data = (
            data.loc[data["model"] == model]
            .set_index("k")
            .reindex(list(ks))
        )

        means = model_data["mean"].to_numpy(dtype=float)
        lower = model_data["ci_lower"].to_numpy(dtype=float)
        upper = model_data["ci_upper"].to_numpy(dtype=float)

        offset = (
            index - (len(DEFAULT_MODELS) - 1) / 2
        ) * width

        x = positions + offset

        ax.bar(
            x,
            means,
            width=width,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            alpha=0.85,
        )

        # Draw vertical confidence interval lines.
        ax.vlines(
            x,
            lower,
            upper,
            color="black",
            linewidth=1.3,
            zorder=5,
        )

        # Draw lower confidence interval caps.
        ax.hlines(
            lower,
            x - width * 0.18,
            x + width * 0.18,
            color="black",
            linewidth=1.3,
            zorder=5,
        )

        # Draw upper confidence interval caps.
        ax.hlines(
            upper,
            x - width * 0.18,
            x + width * 0.18,
            color="black",
            linewidth=1.3,
            zorder=5,
        )

    label = METRIC_LABELS[metric]
    ax.set_title(
        f"{label} Comparison with "
        f"{confidence_pct:g}% Confidence Intervals",
        fontsize=15,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Recommendations (K)")
    ax.set_ylabel(label)
    ax.set_xticks(positions)
    ax.set_xticklabels(list(ks))

    maximum = max(
        float(data["mean"].max()),
        float(data["ci_upper"].max()),
    )

    ax.set_ylim(
        0,
        max(0.05, maximum * 1.15),
    )

    ax.legend(
        title="Recommendation Model",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    ax.grid(axis="y", alpha=0.3)

    return save_figure(
        fig,
        output_path,
        dpi,
    )

def generate_confidence_interval_plots(
    frame: pd.DataFrame,
    output_dir: str | Path,
    ks=DEFAULT_K_VALUES,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    random_seed: int = 42,
    dpi: int = 300,
) -> list[Path]:
    # Generate confidence interval figures for all ranking metrics.
    summary = summarize_confidence_intervals(
        frame=frame,
        ks=ks,
        metrics=DEFAULT_METRICS,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for metric in DEFAULT_METRICS:
        path = plot_metric_confidence_intervals(
            summary=summary,
            metric=metric,
            output_path=(
                output_dir / f"{metric}_confidence_intervals.png"
            ),
            ks=ks,
            dpi=dpi,
        )

        paths.append(path)

    return paths