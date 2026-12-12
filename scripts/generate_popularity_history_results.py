from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archetyperec.data.split import split_per_user

def main():
    # Load the original model split settings.
    config_path = (
        ROOT / "artifacts/final_lightgcn/config.yaml"
    )

    config = yaml.safe_load(config_path.read_text())
    split = config["split"]

    # Recreate the original training split.
    interactions = pd.read_parquet(
        ROOT / "data/processed/interactions.parquet"
    )

    interactions = split_per_user(
        interactions.drop(columns="split"),
        split["val_frac"],
        split["test_frac"],
        split["seed"],
    )

    train = interactions[
        interactions["split"] == "train"
    ].copy()

    output = ROOT / "results/beyond_accuracy/full"
    output.mkdir(parents=True, exist_ok=True)

    # Load training game popularity.
    popularity = pd.read_csv(
        output / "training_item_popularity.csv",
        dtype={"item_id": str},
    )

    popularity_map = popularity.set_index(
        "item_id"
    )["training_popularity"]

    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    train["popularity"] = train["item_id"].map(
        popularity_map
    )

    if train["popularity"].isna().any():
        raise ValueError("Missing training popularity values.")

    # Calculate each player's historical game popularity.
    history = train.groupby("user_id")[
        "popularity"
    ].mean()

    # Load the verified saved recommendations.
    recommendations = pd.read_parquet(
        ROOT / "artifacts/final_evaluation/recommendations.parquet"
    )

    recommendations["user_id"] = (
        recommendations["user_id"].astype(str)
    )

    recommendations["item_id"] = (
        recommendations["item_id"].astype(str)
    )

    recommendations["popularity"] = (
        recommendations["item_id"].map(popularity_map)
    )

    if recommendations["popularity"].isna().any():
        raise ValueError("Missing recommendation popularity values.")

    rows = []

    # Compare recommendations with player histories.
    for model, group in recommendations.groupby("model"):
        for k in (10, 20, 50):
            selected = group[group["rank"] <= k]

            recommended = selected.groupby("user_id")[
                "popularity"
            ].mean()

            comparison = pd.DataFrame({
                "history": history,
                "recommended": recommended,
            })

            if comparison.isna().any().any():
                raise ValueError("Player history mismatch.")

            difference = (
                comparison["recommended"]
                - comparison["history"]
            )

            rows.append({
                "model": model,
                "k": k,
                "n_users": len(comparison),
                "history_popularity": comparison["history"].mean(),
                "recommended_popularity": comparison["recommended"].mean(),
                "popularity_difference": difference.mean(),
                "relative_difference_pct": (
                    difference.mean()
                    / comparison["history"].mean()
                    * 100
                ),
            })

    results = pd.DataFrame(rows)

    if len(results) != 12:
        raise ValueError("Expected 12 model comparisons.")

    if not results["n_users"].eq(len(history)).all():
        raise ValueError("Player count mismatch.")

    # Save the comparison table.
    results.to_csv(
        output / "popularity_history_comparison.csv",
        index=False,
    )

    # Generate the comparison graph.
    plot_data = results.pivot(
        index="model",
        columns="k",
        values="popularity_difference",
    )

    ax = plot_data.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Recommendation Popularity vs Player History")
    ax.set_xlabel("Recommendation Model")
    ax.set_ylabel("Difference in Average Game Popularity")
    ax.legend(title="K")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        output / "popularity_history_comparison.png",
        dpi=300,
    )

    plt.close()

    print(results.to_string(index=False))
    print("\nPlayers:", len(history))
    print("Model comparisons:", len(results))
    print("POPULARITY HISTORY COMPARISON: PASSED")


if __name__ == "__main__":
    main()