from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/tuning/lightgcn_dev/trials.csv"
OUTPUT = ROOT / "results/experimental/final/tuning"

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Load completed Optuna development trials.
    trials = pd.read_csv(SOURCE)
    trials = trials[
        trials["state"] == "COMPLETE"
    ].copy()

    parameters = [
        "model.dim",
        "model.layers",
        "model.lr",
        "model.reg",
        "model.batch_size",
        "model.edge_dropout",
    ]

    metric = "val_ndcg@20"
    trials = trials.dropna(
        subset=parameters + [metric]
    )

    if trials.empty:
        raise ValueError("No completed tuning trials found.")

    sns.set_theme(style="whitegrid")

    # Group regularization values into logarithmic ranges.
    trials["reg_range"] = pd.cut(
        trials["model.reg"],
        bins=[0, 0.0001, 0.001, 0.01, np.inf],
        labels=[
            "<=0.0001",
            "0.0001-0.001",
            "0.001-0.01",
            ">0.01",
        ],
    )

    # Calculate mean validation nDCG for observed settings.
    heatmap = trials.pivot_table(
        index="model.dim",
        columns="reg_range",
        values=metric,
        aggfunc="mean",
        observed=False,
    )

    counts = trials.pivot_table(
        index="model.dim",
        columns="reg_range",
        values=metric,
        aggfunc="count",
        observed=False,
    )

    counts = counts.reindex(
        index=heatmap.index,
        columns=heatmap.columns,
    )

    annotations = heatmap.copy().astype(object)
    for row in heatmap.index:
        for col in heatmap.columns:
            value = heatmap.loc[row, col]

            annotations.loc[row, col] = (
                f"{value:.4f}\n(n={int(counts.loc[row, col])})"
                if pd.notna(value)
                else ""
            )

    # Generate the tuning heatmap.
    plt.figure(figsize=(10, 6))
    sns.heatmap(
        heatmap,
        annot=annotations,
        fmt="",
        cmap="YlGnBu",
        mask=heatmap.isna(),
        cbar_kws={"label": "Mean Validation nDCG@20"},
    )

    plt.title(
        "LightGCN Development Tuning: "
        "Dimension vs Regularization"
    )

    plt.xlabel("Regularization Range")
    plt.ylabel("Embedding Dimension")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "tuning_dim_reg_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Save the heatmap values and trial counts.
    heatmap.to_csv(
        OUTPUT / "tuning_dim_reg_heatmap.csv"
    )

    counts.to_csv(
        OUTPUT / "tuning_dim_reg_trial_counts.csv"
    )

    # Prepare parallel coordinates using completed trials.
    plot_data = trials[
        parameters + [metric]
    ].copy()

    # Use logarithmic scales for small parameter values.
    plot_data["model.lr"] = np.log10(
        plot_data["model.lr"]
    )

    plot_data["model.reg"] = np.log10(
        plot_data["model.reg"]
    )

    minimum = plot_data.min()
    maximum = plot_data.max()
    ranges = (maximum - minimum).replace(0, 1)
    normalized = (
        plot_data - minimum
    ) / ranges

    labels = [
        "Dimension",
        "Layers",
        "Log Learning Rate",
        "Log Regularization",
        "Batch Size",
        "Edge Dropout",
        "Validation nDCG@20",
    ]

    fig, ax = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(labels))

    # Color trials according to validation performance.
    scores = trials[metric].to_numpy()
    norm = plt.Normalize(
        vmin=scores.min(),
        vmax=scores.max(),
    )

    cmap = plt.get_cmap("viridis")
    for index, row in enumerate(
        normalized.to_numpy()
    ):
        ax.plot(
            positions,
            row,
            color=cmap(norm(scores[index])),
            alpha=0.65,
            linewidth=1.5,
        )

    # Highlight the best completed trial.
    best_position = int(np.argmax(scores))
    ax.plot(
        positions,
        normalized.iloc[best_position].to_numpy(),
        color="red",
        linewidth=2.5,
        label="Best Trial",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Normalized Parameter Values")
    ax.set_title(
        "LightGCN Optuna Development Trials: "
        "Parallel Coordinates"
    )

    ax.legend(loc="upper left")
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(
            norm=norm,
            cmap=cmap,
        ),
        ax=ax,
    )

    colorbar.set_label("Validation nDCG@20")
    plt.tight_layout()
    plt.savefig(
        OUTPUT / "tuning_parallel_coordinates.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Completed trials:", len(trials))
    print(
        "Best trial:",
        trials.iloc[best_position]["number"],
    )

    print(
        "Best validation nDCG@20:",
        scores.max(),
    )

    print("Heatmap generated: PASSED")
    print("Parallel coordinates generated: PASSED")
    print("FINAL TUNING VISUALIZATIONS COMPLETE")


if __name__ == "__main__":
    main()