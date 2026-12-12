# Beyond-accuracy visualizations for Part C.

from __future__ import annotations
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
METRIC_LABELS = {
    "coverage": "Catalog Coverage",
    "popularity_bias": "Popularity Bias",
    "long_tail_share": "Long-Tail Share",
    "novelty": "Novelty",
    "diversity": "Intra-List Diversity",
    "personalization": "Personalization",
}

METRIC_FILENAMES = {
    "coverage": "coverage_comparison.png",
    "popularity_bias": "popularity_bias_comparison.png",
    "long_tail_share": "long_tail_comparison.png",
    "novelty": "novelty_comparison.png",
    "diversity": "diversity_comparison.png",
    "personalization": "personalization_comparison.png",
}

BOUNDED_METRICS = {
    "coverage",
    "long_tail_share",
    "diversity",
    "personalization",
}

METRIC_AXIS_LABELS = {
    "coverage": "Fraction of Catalog Recommended",
    "popularity_bias": "Mean Training Users per Game",
    "long_tail_share": "Fraction of Long-Tail Recommendations",
    "novelty": "Mean Self-Information (bits)",
    "diversity": "Mean Cosine Distance",
    "personalization": "Mean Jaccard Distance",
}

# ============================================================
# RESULT VALIDATION
# ============================================================
def validate_beyond_accuracy_summary(
    summary: pd.DataFrame,
) -> None:
    """Validate beyond-accuracy metric results."""
    required = {
        "model",
        "k",
        *METRIC_LABELS,
    }

    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            f"Missing beyond-accuracy columns: "
            f"{sorted(missing)}"
        )

    if summary.empty:
        raise ValueError(
            "Beyond-accuracy summary cannot be empty"
        )

    if summary[["model", "k"]].isna().any().any():
        raise ValueError("Missing model or K values")

    if not summary["model"].isin(MODEL_LABELS).all():
        raise ValueError("Unknown recommendation model")

    k_values = pd.to_numeric(
        summary["k"],
        errors="raise",
    )

    if (
        not np.isfinite(k_values).all()
        or (k_values <= 0).any()
        or (k_values % 1 != 0).any()
    ):
        raise ValueError("Invalid K values")

    normalized = summary.assign(k=k_values)

    if normalized.duplicated(["model", "k"]).any():
        raise ValueError(
            "Duplicate model and K combinations"
        )

    for metric in METRIC_LABELS:
        values = pd.to_numeric(
            summary[metric],
            errors="raise",
        )

        # Diversity and personalization may be undefined
        # when insufficient metadata or users are available.

        if metric in {"diversity", "personalization"}:
            values = values.dropna()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid values for {metric}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative values for {metric}"
            )

        if metric in BOUNDED_METRICS:
            if (values > 1).any():
                raise ValueError(
                    f"{metric} must be between zero and one"
                )

# ============================================================
# BEYOND-ACCURACY METRIC COMPARISONS
# ============================================================
def plot_beyond_accuracy_metric(
    summary: pd.DataFrame,
    metric: str,
    output_path: str | Path,
    ks=(10, 20, 50),
    dpi: int = 300,
) -> Path:
    # Compare one beyond-accuracy metric across models.
    validate_beyond_accuracy_summary(summary)

    if metric not in METRIC_LABELS:
        raise ValueError(
            f"Unknown beyond-accuracy metric: {metric}"
        )

    frame = summary.copy()
    frame["k"] = pd.to_numeric(
        frame["k"],
        errors="raise",
    ).astype(int)

    frame[metric] = pd.to_numeric(
        frame[metric],
        errors="raise",
    )

    frame = frame.loc[
        frame["k"].isin(ks)
    ].dropna(subset=[metric])

    if frame.empty:
        raise ValueError(
            f"No available results for {metric}"
        )

    frame["model_label"] = frame["model"].map(
        MODEL_LABELS
    )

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

    k_order = sorted(
        frame["k"].unique()
    )

    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
    )

    fig, ax = plt.subplots(
        figsize=(11, 6),
    )

    sns.barplot(
        data=frame,
        x="k",
        y=metric,
        hue="model_label",
        order=k_order,
        hue_order=model_order,
        palette=palette,
        errorbar=None,
        ax=ax,
    )

    ax.set_title(
        f"{METRIC_LABELS[metric]} by Recommendation Model",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Number of Recommendations (K)")
    ax.set_ylabel(METRIC_AXIS_LABELS[metric])

    if metric in BOUNDED_METRICS:
        ax.set_ylim(0, 1.05)
    else:
        maximum = float(frame[metric].max())
        ax.set_ylim(
            0,
            max(maximum * 1.20, 1),
        )

    ax.legend(
        title="Recommendation Model",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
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
# RECOMMENDATION FREQUENCY VALIDATION
# ============================================================
def validate_recommendation_frequency(
    frequency: pd.DataFrame,
) -> None:
    """Validate recommendation frequency results."""
    required = {
        "model",
        "k",
        "item_id",
        "popularity_rank",
        "training_popularity",
        "recommendation_count",
        "is_long_tail",
    }

    missing = required - set(frequency.columns)

    if missing:
        raise ValueError(
            f"Missing frequency columns: {sorted(missing)}"
        )

    if frequency.empty:
        raise ValueError(
            "Recommendation frequency cannot be empty"
        )

    if frequency[list(required)].isna().any().any():
        raise ValueError("Missing frequency values")

    if not frequency["model"].isin(MODEL_LABELS).all():
        raise ValueError("Unknown recommendation model")

    normalized = frequency.copy()

    for column in (
        "k",
        "popularity_rank",
        "training_popularity",
        "recommendation_count",
    ):
        values = pd.to_numeric(
            normalized[column],
            errors="raise",
        )

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(
                f"Invalid frequency values: {column}"
            )

        normalized[column] = values.astype(int)

    if (
        (normalized["k"] <= 0).any()
        or (normalized["popularity_rank"] <= 0).any()
    ):
        raise ValueError(
            "K and popularity ranks must be positive"
        )

    if normalized.duplicated(
        ["model", "k", "item_id"]
    ).any():
        raise ValueError(
            "Duplicate recommendation frequency rows"
        )

    if not normalized["is_long_tail"].isin(
        [True, False]
    ).all():
        raise ValueError("Invalid long-tail assignments")

# ============================================================
# RECOMMENDATION FREQUENCY VISUALIZATION
# ============================================================
def plot_recommendation_frequency(
    frequency: pd.DataFrame,
    output_path: str | Path,
    k: int = 20,
    dpi: int = 300,
) -> Path:
    # Compare recommendation frequency with game popularity.
    validate_recommendation_frequency(frequency)
    frame = frequency.copy()
    for column in (
        "k",
        "popularity_rank",
        "training_popularity",
        "recommendation_count",
    ):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

    frame = frame.loc[
        frame["k"] == k
    ].copy()

    if frame.empty:
        raise ValueError(
            f"No frequency results available for K={k}"
        )

    # Verify that all models share the same catalog
    # and training popularity definitions.

    catalog_columns = [
        "item_id",
        "popularity_rank",
        "training_popularity",
        "is_long_tail",
    ]

    reference = None

    for _, group in frame.groupby("model", sort=False):
        catalog = (
            group[catalog_columns]
            .sort_values("popularity_rank")
            .reset_index(drop=True)
        )

        if reference is None:
            reference = catalog

        elif not catalog.equals(reference):
            raise ValueError(
                "Models must share the same popularity catalog"
            )

    expected_ranks = np.arange(
        1,
        len(reference) + 1,
    )

    if not np.array_equal(
        reference["popularity_rank"].to_numpy(),
        expected_ranks,
    ):
        raise ValueError(
            "Popularity ranks must be consecutive"
        )

    sns.set_theme(
        style="whitegrid",
        palette="colorblind",
    )

    fig, ax = plt.subplots(
        figsize=(13, 7),
    )

    ax.plot(
        reference["popularity_rank"],
        reference["training_popularity"],
        color="#555555",
        linestyle="--",
        linewidth=2,
        label="Training Popularity",
    )

    for model in MODEL_LABELS:

        group = frame.loc[
            frame["model"] == model
        ].sort_values("popularity_rank")

        if group.empty:
            continue

        ax.plot(
            group["popularity_rank"],
            group["recommendation_count"],
            color=MODEL_COLORS[model],
            linewidth=1.4,
            alpha=0.85,
            label=MODEL_LABELS[model],
        )

    tail = reference.loc[
        reference["is_long_tail"]
    ]

    if not tail.empty:

        boundary = float(
            tail["popularity_rank"].min()
        ) - 0.5

        ax.axvline(
            boundary,
            color="#777777",
            linestyle=":",
            linewidth=1.5,
        )

        ax.axvspan(
            boundary,
            reference["popularity_rank"].max() + 0.5,
            color="#32966C",
            alpha=0.07,
            label="Long-Tail Catalog",
        )

    ax.set_title(
        f"Recommendation Frequency vs. Training Popularity (K={k})",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Game Rank by Training Popularity"
    )

    ax.set_ylabel(
        "Number of Users / Recommendations"
    )

    # A symmetric logarithmic scale preserves zero counts
    # while making low-frequency games easier to compare.

    ax.set_yscale(
        "symlog",
        linthresh=1,
    )

    ax.set_ylim(bottom=0)
    ax.set_xlim(
        0.5,
        len(reference) + 0.5,
    )

    ax.legend(
        loc="upper right",
        frameon=True,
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
# GENERATE ALL BEYOND-ACCURACY VISUALIZATIONS
# ============================================================
def generate_beyond_accuracy_plots(
    summary: pd.DataFrame,
    frequency: pd.DataFrame,
    output_dir: str | Path,
    ks=(10, 20, 50),
    frequency_k: int = 20,
    dpi: int = 300,
) -> list[Path]:
    #Generate all available beyond-accuracy figures.
    validate_beyond_accuracy_summary(summary)
    validate_recommendation_frequency(frequency)
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []
    selected = summary.loc[
        pd.to_numeric(summary["k"]).isin(ks)
    ]

    for metric, filename in METRIC_FILENAMES.items():

        # Skip unavailable metrics rather than presenting
        # missing values as zero.

        if selected[metric].isna().all():
            continue

        paths.append(
            plot_beyond_accuracy_metric(
                summary=summary,
                metric=metric,
                output_path=output_dir / filename,
                ks=ks,
                dpi=dpi,
            )
        )

    paths.append(
        plot_recommendation_frequency(
            frequency=frequency,
            output_path=(
                output_dir
                / "recommendation_frequency.png"
            ),
            k=frequency_k,
            dpi=dpi,
        )
    )

    return paths