# Dimensionality reduction visualizations.

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from archetyperec.evaluation.dimensionality_reduction import (
    validate_projection,
)

from archetyperec.visualization.training_plots import (
    save_figure,
)

METHOD_LABELS = {
    "pca": "PCA",
    "tsne": "t-SNE",
    "umap": "UMAP",
    "archetypal_analysis": "Archetypal Analysis",
}

# ============================================================
# PCA EXPLAINED VARIANCE
# ============================================================
def plot_pca_explained_variance(
    frame,
    output_path,
    dpi=300,
):
    # Plot individual and cumulative explained variance.
    required = {
        "component",
        "explained_variance",
        "cumulative_variance",
    }

    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(
            "Invalid PCA variance results."
        )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(
        frame["component"],
        frame["explained_variance"] * 100,
        color="#3498DB",
        alpha=0.8,
        label="Individual variance",
    )

    ax.plot(
        frame["component"],
        frame["cumulative_variance"] * 100,
        color="#E67E22",
        marker="o",
        markersize=4,
        linewidth=2,
        label="Cumulative variance",
    )

    ax.axhline(
        90,
        linestyle="--",
        color="gray",
        label="90% variance",
    )

    ax.set_title(
        "PCA Explained Variance",
        fontweight="bold",
    )

    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_ylim(0, 105)
    ax.legend()

    return save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

# ============================================================
# PROJECTION SCATTER PLOTS
# ============================================================
def draw_projection(
    ax,
    projection,
    labels,
    method,
    n_archetypes=None,
):
    # Draw a projection colored by dominant archetype."""
    labels = np.asarray(labels)
    if (
        labels.ndim != 1
        or len(labels) == 0
        or not np.issubdtype(labels.dtype, np.integer)
        or (labels < 0).any()
    ):
        raise ValueError(
            "Invalid archetype labels."
        )

    projection = validate_projection(
        projection,
        len(labels),
    )

    if n_archetypes is None:
        n_archetypes = int(labels.max()) + 1

    if n_archetypes <= labels.max():
        raise ValueError(
            "Archetype labels exceed archetype count."
        )

    colors = sns.color_palette(
        "colorblind",
        n_colors=n_archetypes,
    )

    for label in np.unique(labels):
        mask = labels == label
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=18,
            alpha=0.65,
            color=colors[int(label)],
            label=f"Archetype {label + 1}",
            edgecolors="none",
        )

    name = METHOD_LABELS.get(method, method)
    ax.set_title(
        f"{name} Player Projection",
        fontweight="bold",
    )

    if method == "pca":
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
    else:
        ax.set_xlabel(f"{name} Dimension 1")
        ax.set_ylabel(f"{name} Dimension 2")

    ax.legend(
        fontsize=8,
        markerscale=1.4,
    )

def plot_dimensionality_projection(
    projection,
    labels,
    method,
    output_path,
    n_archetypes=None,
    dpi=300,
):
    # Create an individual projection figure.
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_projection(
        ax,
        projection,
        labels,
        method,
        n_archetypes=n_archetypes,
    )

    return save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

# ============================================================
# PROJECTION COMPARISON
# ============================================================
def plot_dimensionality_comparison(
    comparison,
    output_path,
    dpi=300,
):
    # Display all projection methods side by side.
    projections = comparison["projections"]
    if not projections:
        raise ValueError(
            "No projections available."
        )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        1,
        len(projections),
        figsize=(6 * len(projections), 6),
        squeeze=False,
    )

    for ax, (method, projection) in zip(
        axes.ravel(),
        projections.items(),
    ):
        draw_projection(
            ax,
            projection,
            comparison["dominant_labels"],
            method,
            n_archetypes=comparison["n_archetypes"],
        )

    fig.suptitle(
        "Dimensionality Reduction Comparison",
        fontsize=16,
        fontweight="bold",
    )

    return save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

# ============================================================
# ARCHETYPES VS PCA
# ============================================================
def plot_archetypes_vs_pca(
    frame,
    output_path,
    dpi=300,
):
    # Compare embedding reconstruction quality.
    required = {
        "method",
        "explained_variance",
        "rmse",
        "mean_reconstruction_error",
    }

    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(
            "Invalid reconstruction results."
        )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    metrics = (
        (
            "explained_variance",
            "Explained Variance (%)",
            100,
        ),
        (
            "rmse",
            "Root Mean Squared Error",
            1,
        ),
        (
            "mean_reconstruction_error",
            "Mean Reconstruction Error",
            1,
        ),
    )

    labels = [
        METHOD_LABELS.get(method, method)
        for method in frame["method"]
    ]

    colors = [
        "#2E8B57"
        if method == "archetypal_analysis"
        else "#3498DB"
        for method in frame["method"]
    ]

    for ax, (metric, title, multiplier) in zip(
        axes,
        metrics,
    ):
        values = frame[metric] * multiplier
        bars = ax.bar(
            labels,
            values,
            color=colors,
            alpha=0.85,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
            fontsize=9,
        )

        ax.set_title(
            title,
            fontweight="bold",
        )

        ax.tick_params(
            axis="x",
            labelrotation=15,
        )

        ax.margins(y=0.15)

    fig.suptitle(
        "Archetypal Analysis vs. PCA",
        fontsize=16,
        fontweight="bold",
    )

    return save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

# ============================================================
# GENERATE ALL FIGURES
# ============================================================
def generate_dimensionality_plots(
    comparison,
    reconstruction_results,
    output_dir,
    dpi=300,
):
    # Generate all dimensionality reduction figures.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = [
        plot_pca_explained_variance(
            comparison["pca_variance"],
            output_dir / "pca_explained_variance.png",
            dpi=dpi,
        )
    ]

    for method, projection in (
        comparison["projections"].items()
    ):
        paths.append(
            plot_dimensionality_projection(
                projection,
                comparison["dominant_labels"],
                method,
                output_dir / f"{method}_projection.png",
                n_archetypes=comparison["n_archetypes"],
                dpi=dpi,
            )
        )

    paths.append(
        plot_dimensionality_comparison(
            comparison,
            output_dir / "dimensionality_comparison.png",
            dpi=dpi,
        )
    )

    paths.append(
        plot_archetypes_vs_pca(
            reconstruction_results,
            output_dir / "archetypes_vs_pca.png",
            dpi=dpi,
        )
    )

    return paths