# Clustering visualizations for Part C.

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from archetyperec.visualization.training_plots import (
    save_figure,
)

METHOD_LABELS = {
    "archetypal_analysis": "Archetypal Analysis",
    "kmeans": "K-Means++",
    "gaussian_mixture": "Gaussian Mixture",
    "ward": "Ward Clustering",
    "hdbscan": "HDBSCAN",
}

METHOD_COLORS = {
    "archetypal_analysis": "#2E8B57",
    "kmeans": "#3498DB",
    "gaussian_mixture": "#E67E22",
    "ward": "#9467BD",
    "hdbscan": "#7F8C8D",
}

METRIC_LABELS = {
    "silhouette": "Silhouette Score",
    "davies_bouldin": "Davies-Bouldin Index",
    "calinski_harabasz": "Calinski-Harabasz Score",
    "coverage": "Cluster Coverage",
    "noise_share": "Noise Share",
}

# ============================================================
# RESULT VALIDATION
# ============================================================
def validate_clustering_results(frame):
    required = {
        "method",
        "n_clusters",
        "n_samples",
        "n_clustered",
        "n_noise",
        "coverage",
        "noise_share",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    }

    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing clustering columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Clustering results cannot be empty."
        )

    if frame["method"].duplicated().any():
        raise ValueError(
            "Duplicate clustering methods."
        )

    unknown = set(frame["method"]) - set(METHOD_LABELS)
    if unknown:
        raise ValueError(
            f"Unknown clustering methods: {unknown}"
        )

    for column in ("coverage", "noise_share"):
        values = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        if not values.between(0, 1).all():
            raise ValueError(
                f"Invalid {column} values."
            )

    if not np.allclose(
        frame["coverage"] + frame["noise_share"],
        1.0,
    ):
        raise ValueError(
            "Coverage and noise share must sum to one."
        )

    for metric in (
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    ):
        values = pd.to_numeric(
            frame[metric],
            errors="raise",
        ).dropna()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid {metric} values."
            )

        if metric == "silhouette":
            if not values.between(-1, 1).all():
                raise ValueError(
                    "Invalid silhouette scores."
                )

        elif (values < 0).any():
            raise ValueError(
                f"Invalid {metric} values."
            )

    return frame.copy()

# ============================================================
# INDIVIDUAL METRIC VISUALIZATIONS
# ============================================================
def draw_clustering_metric(
    ax,
    frame,
    metric,
):
    if metric not in METRIC_LABELS:
        raise ValueError(
            f"Unsupported clustering metric: {metric}"
        )

    labels = [
        METHOD_LABELS[method]
        for method in frame["method"]
    ]

    colors = [
        METHOD_COLORS[method]
        for method in frame["method"]
    ]

    values = frame[metric].to_numpy(
        dtype=float
    )

    positions = np.arange(len(frame))
    bars = ax.bar(
        positions,
        np.nan_to_num(values, nan=0.0),
        color=colors,
        edgecolor="white",
    )

    ax.set_xticks(
        positions,
        labels,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        METRIC_LABELS[metric]
    )

    direction = (
        "Lower is better"
        if metric in (
            "davies_bouldin",
            "noise_share",
        )
        else "Higher is better"
    )

    ax.set_title(
        f"{METRIC_LABELS[metric]}\n{direction}"
    )

    for bar, value in zip(bars, values):
        if np.isnan(value):
            label = "N/A"
            height = 0
        else:
            label = f"{value:.3f}"
            height = value

        ax.annotate(
            label,
            (
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 5 if height >= 0 else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
        )

    if metric == "silhouette":
        ax.set_ylim(
            min(-0.1, np.nan_to_num(values).min() - 0.1),
            1.1,
        )

    elif metric in ("coverage", "noise_share"):
        ax.set_ylim(0, 1.15)

    else:
        ax.margins(y=0.15)

    ax.grid(
        axis="y",
        alpha=0.25,
    )

def plot_clustering_metric(
    frame,
    metric,
    output_path,
    dpi=300,
):
    frame = validate_clustering_results(frame)
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        draw_clustering_metric(
            ax,
            frame,
            metric,
        )

        fig.text(
            0.5,
            0.01,
            "Noise points are excluded from internal "
            "clustering scores; coverage may differ.",
            ha="center",
            fontsize=9,
        )

        fig.subplots_adjust(bottom=0.24)
        return save_figure(
            fig,
            output_path,
            dpi=dpi,
        )

# ============================================================
# COMBINED CLUSTERING COMPARISON
# ============================================================
def plot_clustering_comparison(
    frame,
    output_path,
    dpi=300,
):
    frame = validate_clustering_results(frame)
    metrics = (
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "coverage",
    )

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(15, 11),
        )

        for ax, metric in zip(
            axes.flat,
            metrics,
        ):
            draw_clustering_metric(
                ax,
                frame,
                metric,
            )

        fig.suptitle(
            "Clustering Method Comparison",
            fontsize=17,
            fontweight="bold",
        )

        fig.text(
            0.5,
            0.01,
            "Internal scores exclude noise points. "
            "Compare coverage alongside quality metrics.",
            ha="center",
            fontsize=10,
        )

        fig.tight_layout(
            rect=(0, 0.04, 1, 0.95)
        )

        path = Path(output_path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            fig.savefig(
                path,
                dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
            )

        finally:
            plt.close(fig)

        return path

# ============================================================
# CLUSTER SIZE DISTRIBUTION
# ============================================================
def plot_cluster_sizes(
    frame,
    output_path,
    dpi=300,
):
    required = {
        "method",
        "cluster_label",
        "n_users",
        "is_noise",
    }

    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing cluster size columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Cluster size results cannot be empty."
        )

    unknown = set(frame["method"]) - set(METHOD_LABELS)
    if unknown:
        raise ValueError(
            f"Unknown clustering methods: {unknown}"
        )

    counts = pd.to_numeric(
        frame["n_users"],
        errors="raise",
    )

    if (
        not np.isfinite(counts).all()
        or (counts <= 0).any()
        or not np.equal(counts, np.floor(counts)).all()
    ):
        raise ValueError(
            "Invalid cluster sizes."
        )

    methods = frame["method"].unique()
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(
            len(methods),
            1,
            figsize=(12, 3 * len(methods)),
            squeeze=False,
        )

        for ax, method in zip(
            axes.flat,
            methods,
        ):
            data = frame.loc[
                frame["method"] == method
            ]

            colors = [
                "#B0B0B0"
                if noise
                else METHOD_COLORS[method]
                for noise in data["is_noise"]
            ]

            ax.bar(
                data["cluster_label"],
                data["n_users"],
                color=colors,
            )

            ax.set_title(
                METHOD_LABELS[method]
            )

            ax.set_ylabel("Players")

            ax.tick_params(
                axis="x",
                rotation=30,
            )

        fig.suptitle(
            "Cluster Size Distribution",
            fontsize=16,
            fontweight="bold",
        )

        return save_figure(
            fig,
            output_path,
            dpi=dpi,
        )

# ============================================================
# K-MEANS ELBOW VISUALIZATION
# ============================================================
def plot_kmeans_elbow(
    frame,
    output_path,
    dpi=300,
):
    required = {
        "k",
        "inertia",
    }

    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing elbow columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Elbow results cannot be empty."
        )

    data = frame.copy()
    data["k"] = pd.to_numeric(
        data["k"],
        errors="raise",
    )

    data["inertia"] = pd.to_numeric(
        data["inertia"],
        errors="raise",
    )

    if data["k"].duplicated().any():
        raise ValueError(
            "Duplicate cluster counts."
        )

    if (
        not np.isfinite(data["k"]).all()
        or (data["k"] < 2).any()
        or not np.equal(
            data["k"],
            np.floor(data["k"]),
        ).all()
    ):
        raise ValueError(
            "Invalid cluster counts."
        )

    if (
        not np.isfinite(data["inertia"]).all()
        or (data["inertia"] < 0).any()
    ):
        raise ValueError(
            "Invalid inertia values."
        )

    data = data.sort_values("k")
    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.plot(
            data["k"],
            data["inertia"],
            color=METHOD_COLORS["kmeans"],
            marker="o",
            linewidth=2.5,
            markersize=7,
        )

        ax.set_title(
            "K-Means++ Elbow Analysis",
            fontsize=15,
            fontweight="bold",
        )

        ax.set_xlabel(
            "Number of Clusters (K)"
        )

        ax.set_ylabel(
            "Within-Cluster Sum of Squares"
        )

        ax.set_xticks(data["k"])
        return save_figure(
            fig,
            output_path,
            dpi=dpi,
        )

# ============================================================
# GENERATE ALL CLUSTERING VISUALIZATIONS
# ============================================================
def generate_clustering_plots(
    comparison,
    elbow_results,
    output_dir,
    dpi=300,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = comparison["metrics"]
    paths = []
    for metric in (
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    ):
        paths.append(
            plot_clustering_metric(
                frame=metrics,
                metric=metric,
                output_path=(
                    output_dir
                    / f"clustering_{metric}.png"
                ),
                dpi=dpi,
            )
        )

    paths.append(
        plot_clustering_comparison(
            frame=metrics,
            output_path=(
                output_dir
                / "clustering_comparison.png"
            ),
            dpi=dpi,
        )
    )

    paths.append(
        plot_cluster_sizes(
            frame=comparison["cluster_sizes"],
            output_path=(
                output_dir
                / "cluster_size_distribution.png"
            ),
            dpi=dpi,
        )
    )

    paths.append(
        plot_kmeans_elbow(
            frame=elbow_results,
            output_path=(
                output_dir / "kmeans_elbow.png"
            ),
            dpi=dpi,
        )
    )

    return paths