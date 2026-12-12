# Player segment visualizations for Part C.

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from archetyperec.evaluation.segment_analysis import (
    summarize_segment_performance,
)

from archetyperec.visualization.metric_plots import (
    MODEL_LABELS,
    MODEL_COLORS,
)

from archetyperec.visualization.training_plots import (
    save_figure,
)

# ============================================================
# VISUALIZATION CONFIGURATION
# ============================================================
SEGMENT_ORDERS = {
    "activity_segment": [
        "light",
        "moderate",
        "heavy",
    ],
    "popularity_segment": [
        "niche",
        "mixed",
        "mainstream",
    ],
}

SEGMENT_LABELS = {
    "activity_segment": "Player Activity",
    "popularity_segment": "Game Popularity Preference",
    "dominant_archetype": "Dominant Archetype",
}

# ============================================================
# PLAYER SEGMENT SIZE VISUALIZATION
# ============================================================
def plot_segment_sizes(
    segments: pd.DataFrame,
    segment_column: str,
    output_path: str | Path,
    dpi: int = 300,
) -> Path:
    # Visualize the number of players in each segment.
    if segment_column not in segments.columns:
        raise ValueError(
            f"Missing segment column: {segment_column}"
        )

    if segments.empty:
        raise ValueError("Segment data cannot be empty")

    if segments[segment_column].isna().any():
        raise ValueError("Missing segment values")

    counts = segments[segment_column].value_counts()

    if segment_column in SEGMENT_ORDERS:
        counts = counts.reindex(
            SEGMENT_ORDERS[segment_column],
            fill_value=0,
        )
    else:
        counts = counts.sort_index()

    label = SEGMENT_LABELS.get(
        segment_column,
        segment_column.replace("_", " ").title(),
    )

    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
    )

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    bars = ax.bar(
        counts.index.astype(str),
        counts.values,
        color="#3498DB",
        edgecolor="white",
        width=0.65,
    )

    ax.bar_label(
        bars,
        padding=4,
        fmt="%d",
        fontsize=10,
    )

    ax.set_title(
        f"Player Distribution by {label}",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(label)
    ax.set_ylabel("Number of Players")
    ax.set_ylim(
        0,
        max(float(counts.max()) * 1.15, 1),
    )

    ax.grid(
        axis="x",
        visible=False,
    )

    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return output_path

# ============================================================
# SEGMENT PERFORMANCE COMPARISON
# ============================================================
def plot_segment_performance(
    summary: pd.DataFrame,
    segment_column: str,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Compare recommendation performance across segments.
    required = {
        "model",
        segment_column,
        metric,
    }

    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            f"Missing segment performance columns: "
            f"{sorted(missing)}"
        )

    if summary.empty:
        raise ValueError(
            "Segment performance data cannot be empty"
        )

    frame = summary.copy()

    if frame[list(required)].isna().any().any():
        raise ValueError(
            "Missing segment performance values"
        )

    if frame.duplicated(
        ["model", segment_column]
    ).any():
        raise ValueError(
            "Duplicate model and segment combinations"
        )

    frame[metric] = pd.to_numeric(
        frame[metric],
        errors="raise",
    )

    if not np.isfinite(frame[metric]).all():
        raise ValueError("Non-finite metric values")

    if not frame[metric].between(0, 1).all():
        raise ValueError(
            "Metric values must be between zero and one"
        )

    frame["model_label"] = frame["model"].map(
        MODEL_LABELS
    )

    if frame["model_label"].isna().any():
        raise ValueError("Unknown recommendation model")

    model_order = [
        label
        for model, label in MODEL_LABELS.items()
        if model in frame["model"].unique()
    ]

    palette = {
        MODEL_LABELS[model]: color
        for model, color in MODEL_COLORS.items()
        if model in MODEL_LABELS
    }

    segment_order = SEGMENT_ORDERS.get(
        segment_column,
        sorted(frame[segment_column].unique()),
    )

    label = SEGMENT_LABELS.get(
        segment_column,
        segment_column.replace("_", " ").title(),
    )

    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
    )

    fig, ax = plt.subplots(
        figsize=(12, 6),
    )

    sns.barplot(
        data=frame,
        x=segment_column,
        y=metric,
        hue="model_label",
        order=segment_order,
        hue_order=model_order,
        palette=palette,
        errorbar=None,
        ax=ax,
    )

    ax.set_title(
        f"Recommendation Performance by {label}",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(label)
    ax.set_ylabel(metric.upper())
    ax.set_ylim(
        0,
        min(
            1.05,
            max(float(frame[metric].max()) * 1.25, 0.1),
        ),
    )

    ax.legend(
        title="Recommendation Model",
        loc="upper right",
        frameon=True,
    )

    ax.grid(
        axis="x",
        visible=False,
    )

    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return output_path

# ============================================================
# PER-USER METRIC DISTRIBUTION
# ============================================================
def plot_user_metric_distribution(
    frame: pd.DataFrame,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Visualize per-user metric distributions using boxplots.
    required = {
        "user_id",
        "model",
        metric,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing per-user metric columns: "
            f"{sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Per-user metric data cannot be empty"
        )

    data = frame.copy()

    if data[list(required)].isna().any().any():
        raise ValueError(
            "Missing per-user metric values"
        )

    if data.duplicated(
        ["user_id", "model"]
    ).any():
        raise ValueError(
            "Duplicate user and model combinations"
        )

    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    if not np.isfinite(data[metric]).all():
        raise ValueError("Non-finite metric values")

    if not data[metric].between(0, 1).all():
        raise ValueError(
            "Metric values must be between zero and one"
        )

    data["model_label"] = data["model"].map(
        MODEL_LABELS
    )

    if data["model_label"].isna().any():
        raise ValueError("Unknown recommendation model")

    model_order = [
        label
        for model, label in MODEL_LABELS.items()
        if model in data["model"].unique()
    ]

    palette = {
        MODEL_LABELS[model]: color
        for model, color in MODEL_COLORS.items()
        if model in MODEL_LABELS
    }

    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
    )

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    sns.boxplot(
        data=data,
        x="model_label",
        y=metric,
        hue="model_label",
        order=model_order,
        hue_order=model_order,
        palette=palette,
        legend=False,
        width=0.55,
        showfliers=True,
        ax=ax,
    )

    ax.set_title(
        f"Per-User {metric.upper()} Distribution",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Recommendation Model")
    ax.set_ylabel(metric.upper())
    ax.set_ylim(0, 1.02)
    ax.grid(
        axis="x",
        visible=False,
    )

    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return output_path

# ============================================================
# GENERATE ALL PLAYER SEGMENT VISUALIZATIONS
# ============================================================
def generate_segment_plots(
    per_user_metrics: pd.DataFrame,
    segments: pd.DataFrame,
    output_dir: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> list[Path]:

    # "Generate all available player segment figures.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []
    metric_name, separator, k_value = metric.partition("@")

    if not separator or not k_value.isdigit():
        raise ValueError(
            "Metric must use the format metric@K"
        )

    k = int(k_value)
    if k <= 0:
        raise ValueError("K must be positive")

    # Overall per-user performance distribution.
    paths.append(
        plot_user_metric_distribution(
            frame=per_user_metrics,
            output_path=(
                output_dir
                / "user_metric_distribution.png"
            ),
            metric=metric,
            dpi=dpi,
        )
    )

    # Activity, popularity and archetype segments.
    segment_columns = [
        "activity_segment",
        "popularity_segment",
        "dominant_archetype",
    ]

    for column in segment_columns:
        if column not in segments.columns:
            continue

        summary = summarize_segment_performance(
            per_user_metrics=per_user_metrics,
            segments=segments,
            segment_column=column,
            ks=(k,),
            metrics=(metric_name,),
        )

        paths.append(
            plot_segment_sizes(
                segments=segments,
                segment_column=column,
                output_path=(
                    output_dir
                    / f"{column}_sizes.png"
                ),
                dpi=dpi,
            )
        )

        paths.append(
            plot_segment_performance(
                summary=summary,
                segment_column=column,
                output_path=(
                    output_dir
                    / f"{column}_performance.png"
                ),
                metric=metric,
                dpi=dpi,
            )
        )

    return paths