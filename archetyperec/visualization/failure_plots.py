# Visualizations for recommendation failure analysis.

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter
from archetyperec.visualization.training_plots import (
    save_figure,
)

from archetyperec.visualization.metric_plots import (
    MODEL_LABELS,
    MODEL_COLORS,
)

# ============================================================
# VALIDATION
# ============================================================
def validate_failure_summary(frame):
    # Validate aggregate failure rates.
    required = {
        "model",
        "k",
        "n_users",
        "n_failures",
        "failure_rate",
    }

    if not required.issubset(frame.columns):
        raise ValueError("Missing failure summary columns.")

    if frame.empty:
        raise ValueError("Failure summary cannot be empty.")

    rates = pd.to_numeric(
        frame["failure_rate"],
        errors="raise",
    )

    if not np.isfinite(rates).all():
        raise ValueError("Invalid failure rates.")

    if not rates.between(0, 1).all():
        raise ValueError(
            "Failure rates must be between 0 and 1."
        )

# ============================================================
# MODEL FAILURE COMPARISON
# ============================================================
def plot_failure_rate_comparison(
    frame,
    output_path,
    k=20,
    dpi=300,
):
    # Compare model failure rates at a selected K.
    validate_failure_summary(frame)
    data = frame.loc[
        frame["k"] == k
    ].copy()

    if data.empty:
        raise ValueError(f"No results available for K={k}.")

    data = data.sort_values("failure_rate")
    labels = [
        MODEL_LABELS.get(model, model)
        for model in data["model"]
    ]

    colors = [
        MODEL_COLORS.get(model, "#7F8C8D")
        for model in data["model"]
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        labels,
        data["failure_rate"],
        color=colors,
        edgecolor="white",
    )

    ax.bar_label(
        bars,
        labels=[
            f"{rate:.1%}"
            for rate in data["failure_rate"]
        ],
        padding=4,
    )

    ax.set_title(
        f"Recommendation Failure Rates at K={k}",
        fontweight="bold",
    )

    ax.set_ylabel("Players with No Relevant Recommendations")
    ax.set_xlabel("Recommendation Model")
    ax.set_ylim(0, 1.10)
    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_path, dpi=dpi)

    return Path(output_path)

# ============================================================
# FAILURE RATES ACROSS K
# ============================================================
def plot_failure_rate_by_k(
    frame,
    output_path,
    dpi=300,
):
    # Compare failure rates across recommendation lengths.
    validate_failure_summary(frame)
    fig, ax = plt.subplots(figsize=(10, 6))

    for model, group in frame.groupby("model"):
        group = group.sort_values("k")
        ax.plot(
            group["k"],
            group["failure_rate"],
            marker="o",
            linewidth=2,
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model, "#7F8C8D"),
        )

    ax.set_title(
        "Recommendation Failure Rates Across K",
        fontweight="bold",
    )

    ax.set_xlabel("Number of Recommended Games (K)")
    ax.set_ylabel("Failure Rate")
    ax.set_xticks(sorted(frame["k"].unique()))
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, output_path, dpi=dpi)

    return Path(output_path)

# ============================================================
# SEGMENT FAILURE RATES
# ============================================================
def plot_segment_failure_rates(
    frame,
    output_path,
    title,
    dpi=300,
):
    # Compare failure rates across player segments.
    validate_failure_summary(frame)

    if "segment" not in frame.columns:
        raise ValueError("Missing segment column.")

    data = frame.copy()
    data["segment"] = data["segment"].astype(str)
    pivot = data.pivot(
        index="segment",
        columns="model",
        values="failure_rate",
    )

    colors = [
        MODEL_COLORS.get(model, "#7F8C8D")
        for model in pivot.columns
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(
        kind="bar",
        ax=ax,
        color=colors,
        edgecolor="white",
        width=0.8,
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Player Segment")
    ax.set_ylabel("Failure Rate")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.tick_params(axis="x", rotation=0)
    ax.legend(
        [
            MODEL_LABELS.get(model, model)
            for model in pivot.columns
        ],
        title="Model",
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_path, dpi=dpi)

    return Path(output_path)

# ============================================================
# LIGHT PLAYER POPULARITY BIAS
# ============================================================
def plot_light_player_popularity_bias(
    frame,
    output_path,
    dpi=300,
):
    # Visualize popularity-only recommendations.
    required = {
        "model",
        "failure_rate",
        "popular_only_rate",
        "failed_popular_only_rate",
    }

    if not required.issubset(frame.columns):
        raise ValueError("Missing light-player columns.")

    if frame.empty:
        raise ValueError("No light-player results.")

    data = frame.copy()
    data["model"] = data["model"].map(
        lambda model: MODEL_LABELS.get(model, model)
    )

    columns = [
        "failure_rate",
        "popular_only_rate",
        "failed_popular_only_rate",
    ]

    values = data[columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Invalid light-player rates.")

    if not ((values >= 0) & (values <= 1)).all().all():
        raise ValueError("Rates must be between 0 and 1.")

    data[columns] = values
    fig, ax = plt.subplots(figsize=(11, 6))
    data.set_index("model")[columns].plot(
        kind="bar",
        ax=ax,
        color=[
            "#D55E00",
            "#0072B2",
            "#CC79A7",
        ],
        width=0.8,
    )

    ax.set_title(
        "Recommendation Weaknesses Among Light Players",
        fontweight="bold",
    )

    ax.set_xlabel("Recommendation Model")
    ax.set_ylabel("Share of Light Players")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.tick_params(axis="x", rotation=0)
    ax.legend([
        "No Relevant Games",
        "Popular Games Only",
        "Both Conditions",
    ])

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_path, dpi=dpi)

    return Path(output_path)

# ============================================================
# SUCCESS VS FAILURE
# ============================================================
def plot_success_vs_failure(
    frame,
    output_path,
    k=20,
    dpi=300,
):
    # Compare training activity for successful and failed players.
    required = {
        "model",
        "outcome",
        "mean_interaction_count",
    }

    if not required.issubset(frame.columns):
        raise ValueError(
            "Missing success-versus-failure columns."
        )

    if frame.empty:
        raise ValueError("No outcome comparison results.")

    pivot = frame.pivot(
        index="model",
        columns="outcome",
        values="mean_interaction_count",
    )

    pivot = pivot.reindex(
        columns=["Success", "Failure"]
    )

    pivot.index = [
        MODEL_LABELS.get(model, model)
        for model in pivot.index
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        color=["#2E8B57", "#D55E00"],
        edgecolor="white",
    )

    ax.set_title(
        f"Player Activity: Success vs. Failure at K={k}",
        fontweight="bold",
    )

    ax.set_xlabel("Recommendation Model")
    ax.set_ylabel("Mean Number of Training Games")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Recommendation Outcome")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_path, dpi=dpi)

    return Path(output_path)

# ============================================================
# GENERATE ALL AVAILABLE FIGURES
# ============================================================
def generate_failure_plots(
    results_dir,
    output_dir=None,
    primary_k=20,
    dpi=300,
):
    # Generate figures from exported failure analysis tables.
    results_dir = Path(results_dir)
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else results_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.read_csv(
        results_dir / "failure_rates.csv"
    )

    paths = [
        plot_failure_rate_comparison(
            summary,
            output_dir / "failure_rate_comparison.png",
            k=primary_k,
            dpi=dpi,
        ),
        plot_failure_rate_by_k(
            summary,
            output_dir / "failure_rate_by_k.png",
            dpi=dpi,
        ),
    ]

    segment_tables = {
        "activity_failure_rates.csv":
            "Failure Rates by Player Activity",

        "popularity_failure_rates.csv":
            "Failure Rates by Popularity Preference",

        "archetype_failure_rates.csv":
            "Failure Rates by Dominant Archetype",
    }

    for filename, title in segment_tables.items():
        source = results_dir / filename
        if source.exists():
            frame = pd.read_csv(source)
            if not frame.empty:
                paths.append(
                    plot_segment_failure_rates(
                        frame,
                        output_dir / source.with_suffix(
                            ".png"
                        ).name,
                        title=title,
                        dpi=dpi,
                    )
                )

    light_path = (
        results_dir / "light_player_failures.csv"
    )

    if light_path.exists():
        frame = pd.read_csv(light_path)
        if not frame.empty:
            paths.append(
                plot_light_player_popularity_bias(
                    frame,
                    output_dir /
                    "light_player_popularity_bias.png",
                    dpi=dpi,
                )
            )

    comparison_path = (
        results_dir / "success_vs_failure.csv"
    )

    if comparison_path.exists():
        frame = pd.read_csv(comparison_path)
        if (
            not frame.empty
            and "mean_interaction_count" in frame.columns
        ):

            paths.append(
                plot_success_vs_failure(
                    frame,
                    output_dir / "success_vs_failure.png",
                    k=primary_k,
                    dpi=dpi,
                )
            )

    return paths