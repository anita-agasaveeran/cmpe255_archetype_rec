# Archetype analysis visualizations for Part C.

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from archetyperec.evaluation.archetype_analysis import (
    validate_archetype_weights,
    summarize_archetype_weights,
    calculate_membership_entropy,
    calculate_reconstruction_errors,
    summarize_variance_results,
)

from archetyperec.visualization.training_plots import (
    save_figure,
)

# ============================================================
# VISUALIZATION CONFIGURATION
# ============================================================
def get_archetype_colors(k):
    # Return a consistent color palette for archetypes.
    if k <= 0:
        raise ValueError("Archetype count must be positive")

    return sns.color_palette(
        "colorblind",
        n_colors=k,
    )

# ============================================================
# EXPLAINED VARIANCE
# ============================================================
def plot_archetype_variance(
    results,
    output_path,
    dpi=300,
):
    # Plot explained variance across archetype counts.
    frame = summarize_variance_results(results)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        frame["k"],
        frame["variance_explained"] * 100,
        marker="o",
        markersize=8,
        linewidth=2,
        color="#2E8B57",
    )

    for _, row in frame.iterrows():
        ax.annotate(
            f"{row['variance_explained'] * 100:.2f}%",
            (
                row["k"],
                row["variance_explained"] * 100,
            ),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )

    ax.set_title(
        "Variance Explained by Archetype Count",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Number of Archetypes")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_xticks(frame["k"])
    ax.set_ylim(
        min(0, frame["variance_explained"].min() * 100),
        110,
    )

    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# DOMINANT ARCHETYPE DISTRIBUTION
# ============================================================
def plot_archetype_distribution(
    weights,
    output_path,
    dpi=300,
):
    # Plot player counts by dominant archetype.
    summary = summarize_archetype_weights(weights)
    colors = get_archetype_colors(len(summary))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        summary["archetype"],
        summary["dominant_users"],
        color=colors,
        width=0.65,
    )

    labels = [
        f"{count}\n({share:.1%})"
        for count, share in zip(
            summary["dominant_users"],
            summary["dominant_share"],
        )
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=5,
        fontsize=10,
    )

    ax.set_title(
        "Player Distribution by Dominant Archetype",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Dominant Archetype")
    ax.set_ylabel("Number of Players")
    ax.set_ylim(
        0,
        max(
            summary["dominant_users"].max() * 1.25,
            1,
        ),
    )

    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# AVERAGE ARCHETYPE MEMBERSHIP
# ============================================================
def plot_mean_archetype_weights(
    weights,
    output_path,
    dpi=300,
):
    # Plot average player membership per archetype.
    summary = summarize_archetype_weights(weights)
    colors = get_archetype_colors(len(summary))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        summary["archetype"],
        summary["mean_weight"],
        color=colors,
        width=0.65,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.2%}"
            for value in summary["mean_weight"]
        ],
        padding=5,
    )

    ax.axhline(
        1 / len(summary),
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label="Uniform Membership",
    )

    ax.set_title(
        "Average Player Archetype Membership",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Archetype")
    ax.set_ylabel("Mean Membership Weight")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# MEMBERSHIP ENTROPY
# ============================================================
def plot_membership_entropy(
    weights,
    output_path,
    dpi=300,
):
    # Plot how strongly or broadly players mix archetypes.
    entropy = calculate_membership_entropy(weights)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(
        entropy,
        bins=np.linspace(0, 1, 26),
        color="#3498DB",
        edgecolor="white",
        alpha=0.85,
    )

    mean_entropy = float(entropy.mean())
    ax.axvline(
        mean_entropy,
        color="#E67E22",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean_entropy:.3f}",
    )

    ax.set_title(
        "Player Archetype Membership Entropy",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Normalized Entropy "
        "(0 = Specialized, 1 = Uniform)"
    )

    ax.set_ylabel("Number of Players")
    ax.set_xlim(0, 1)
    ax.legend()
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# ARCHETYPE CORNER PROJECTION
# ============================================================
def project_archetype_memberships(weights):
    # Project membership weights onto regular polygon corners.
    weights = validate_archetype_weights(weights)
    k = weights.shape[1]
    if k < 3:
        raise ValueError(
            "Corner projection requires at least three archetypes"
        )

    angles = (
        np.pi / 2
        + np.arange(k) * 2 * np.pi / k
    )

    corners = np.column_stack([
        np.cos(angles),
        np.sin(angles),
    ])

    positions = weights @ corners

    return positions, corners

def plot_archetype_corners(
    weights,
    output_path,
    sample_size=5000,
    random_seed=42,
    dpi=300,
):
    # Visualize players between archetype membership corners."""
    weights = validate_archetype_weights(weights)
    if sample_size <= 0:
        raise ValueError("Sample size must be positive")

    rng = np.random.default_rng(random_seed)
    if len(weights) > sample_size:
        indices = rng.choice(
            len(weights),
            size=sample_size,
            replace=False,
        )

        weights = weights[indices]

    positions, corners = (
        project_archetype_memberships(weights)
    )

    dominant = np.argmax(weights, axis=1)
    k = weights.shape[1]
    colors = get_archetype_colors(k)
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(9, 9))
    polygon = np.vstack([
        corners,
        corners[0],
    ])

    ax.plot(
        polygon[:, 0],
        polygon[:, 1],
        linestyle="--",
        color="#777777",
        linewidth=1.5,
    )

    for index in range(k):
        selected = positions[
            dominant == index
        ]

        ax.scatter(
            selected[:, 0],
            selected[:, 1],
            color=colors[index],
            alpha=0.45,
            s=15,
            label=f"Archetype {index + 1}",
        )

        ax.scatter(
            corners[index, 0],
            corners[index, 1],
            color=colors[index],
            marker="D",
            s=180,
            edgecolor="black",
            linewidth=1,
            zorder=5,
        )

        ax.text(
            corners[index, 0] * 1.13,
            corners[index, 1] * 1.13,
            f"A{index + 1}",
            fontsize=12,
            fontweight="bold",
            ha="center",
            va="center",
        )

    ax.set_title(
        "Player Archetype Membership Projection",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(k, 4),
        frameon=False,
    )

    sns.despine(
        ax=ax,
        left=True,
        bottom=True,
    )

    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# ARCHETYPE TAG-LIFT HEATMAP
# ============================================================
def plot_archetype_tag_lift(
    tag_lift,
    output_path,
    max_tags=25,
    dpi=300,
):
    # Visualize distinctive game tags across archetypes.
    required = {
        "archetype",
        "tag",
        "lift",
    }

    missing = required - set(tag_lift.columns)
    if missing:
        raise ValueError(
            f"Missing tag-lift columns: {sorted(missing)}"
        )

    if tag_lift.empty:
        raise ValueError("Tag-lift data cannot be empty")

    if max_tags <= 0:
        raise ValueError("Maximum tags must be positive")

    frame = tag_lift.copy()

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing tag-lift values")

    if frame.duplicated(
        ["archetype", "tag"]
    ).any():
        raise ValueError("Duplicate tag-lift rows")

    frame["lift"] = pd.to_numeric(
        frame["lift"],
        errors="raise",
    )

    if (
        not np.isfinite(frame["lift"]).all()
        or (frame["lift"] < 0).any()
    ):
        raise ValueError("Invalid tag-lift values")

    matrix = frame.pivot(
        index="tag",
        columns="archetype",
        values="lift",
    )

    if matrix.isna().any().any():
        raise ValueError("Incomplete tag-lift matrix")

    selected_tags = (
        matrix.max(axis=1)
        .sort_values(ascending=False)
        .head(max_tags)
        .index
    )

    matrix = matrix.loc[selected_tags]
    sns.set_theme(style="white")
    fig, ax = plt.subplots(
        figsize=(
            max(9, matrix.shape[1] * 1.5),
            max(5, matrix.shape[0] * 0.45),
        )
    )

    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=1,
        vmin=0,
        vmax=max(2, float(matrix.max().max())),
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={
            "label": "Tag Lift",
        },
        ax=ax,
    )

    ax.set_title(
        "Game Tag Lift by Archetype",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Archetype")
    ax.set_ylabel("Game Tag")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# RECONSTRUCTION ERROR DISTRIBUTION
# ============================================================
def plot_reconstruction_errors(
    user_factors,
    weights,
    archetypes,
    center,
    output_path,
    dpi=300,
):
    # Visualize player embedding reconstruction errors.
    errors = calculate_reconstruction_errors(
        user_factors,
        weights,
        archetypes,
        center,
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(
        errors,
        bins=30,
        color="#3498DB",
        edgecolor="white",
        alpha=0.85,
    )

    mean_error = float(errors.mean())
    ax.axvline(
        mean_error,
        color="#E67E22",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean_error:.4f}",
    )

    ax.set_title(
        "Player Embedding Reconstruction Errors",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Reconstruction Error (L2 Norm)")
    ax.set_ylabel("Number of Players")
    ax.legend()
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# GENERATE ALL ARCHETYPE VISUALIZATIONS
# ============================================================
def generate_archetype_plots(
    artifacts,
    tag_lift,
    output_dir,
    variance_results=None,
    sample_size=5000,
    random_seed=42,
    dpi=300,
):
    # Generate all available archetype visualizations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    weights = validate_archetype_weights(
        artifacts["weights"]
    )

    if variance_results is None:

        variance_results = [{
            "k": weights.shape[1],
            "variance_explained":
                artifacts["variance_explained"],
        }]

    paths = [
        plot_archetype_variance(
            variance_results,
            output_dir / "archetype_variance_explained.png",
            dpi=dpi,
        ),

        plot_archetype_distribution(
            weights,
            output_dir / "archetype_distribution.png",
            dpi=dpi,
        ),

        plot_mean_archetype_weights(
            weights,
            output_dir / "archetype_mean_weights.png",
            dpi=dpi,
        ),

        plot_membership_entropy(
            weights,
            output_dir / "archetype_membership_entropy.png",
            dpi=dpi,
        ),

        plot_archetype_tag_lift(
            tag_lift,
            output_dir / "archetype_tag_lift.png",
            dpi=dpi,
        ),

        plot_reconstruction_errors(
            artifacts["user_factors"],
            weights,
            artifacts["archetypes"],
            artifacts["center"],
            output_dir / "archetype_reconstruction_errors.png",
            dpi=dpi,
        ),
    ]

    if weights.shape[1] >= 3:
        paths.append(
            plot_archetype_corners(
                weights,
                output_dir / "archetype_corners.png",
                sample_size=sample_size,
                random_seed=random_seed,
                dpi=dpi,
            )
        )

    return paths