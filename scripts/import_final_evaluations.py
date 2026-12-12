# Import and verify the saved full-data model evaluations

import numpy as np
import pandas as pd
import yaml

from pathlib import Path
from types import SimpleNamespace
from archetyperec.data.dataset import load_processed
from generate_model_evaluations import (
    validate_dataset_splits,
    load_original_metrics,
    verify_model_metrics,
    export_evaluation_results,
    generate_model_comparison,
)

MODELS = ("popularity", "itemknn", "svd", "lightgcn")
KS = (10, 20, 50)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "final_evaluation"

def main():
    # Load the original training configuration
    config_path = ARTIFACTS / "final_lightgcn/config.yaml"

    with config_path.open() as file:
        config = yaml.safe_load(file)

    split = SimpleNamespace(**config["split"])

    if split.seed != 0:
        raise ValueError("Expected the original seed-0 split.")

    # Recreate the original evaluation split
    data = load_processed(
        ROOT / config["data"]["processed_dir"],
        split=split,
    )

    exclude = validate_dataset_splits(data)
    user_ids = data.user_ids.astype(str)
    item_ids = data.item_ids.astype(str)

    # Confirm the saved model identifier order
    with np.load(
        ARTIFACTS / "final_lightgcn/ids.npz",
        allow_pickle=True,
    ) as ids:
        np.testing.assert_array_equal(
            ids["user_ids"].astype(str), user_ids
        )
        np.testing.assert_array_equal(
            ids["item_ids"].astype(str), item_ids
        )

    original_comparison = pd.read_csv(
        ARTIFACTS / "final_comparison.csv"
    ).set_index("model")

    metric_frames = []
    recommendation_frames = []
    verification_frames = []

    print("Players:", data.n_users)
    print("Games:", data.n_items)
    print("Split seed:", split.seed)

    for model in MODELS:
        print("\nImporting:", model)
        run_dir = ARTIFACTS / f"final_{model}"
        saved = pd.read_parquet(
            run_dir / "per_user_test.parquet"
        ).sort_values("user_index").reset_index(drop=True)

        users = saved["user_index"].to_numpy(dtype=int)

        # Verify player identifiers and ordering
        np.testing.assert_array_equal(
            users, np.arange(data.n_users)
        )

        np.testing.assert_array_equal(
            saved["user_id"].astype(str).to_numpy(),
            user_ids[users],
        )

        # Verify interaction counts against the original split
        np.testing.assert_array_equal(
            saved["n_seen"].to_numpy(),
            np.diff(exclude.indptr)[users],
        )

        np.testing.assert_array_equal(
            saved["n_heldout"].to_numpy(),
            np.diff(data.test.indptr)[users],
        )

        # Convert saved recommendation indices into game IDs
        top_items = np.stack(saved["top_items"].to_numpy())

        if top_items.shape != (len(users), max(KS)):
            raise ValueError("Unexpected recommendation shape.")

        if not np.issubdtype(top_items.dtype, np.integer):
            raise ValueError("Expected integer game indices.")

        if top_items.min() < 0 or top_items.max() >= data.n_items:
            raise ValueError("Invalid recommendation indices.")

        if np.any(np.diff(np.sort(top_items, axis=1), axis=1) == 0):
            raise ValueError("Duplicate recommended games.")

        rows = np.repeat(users, max(KS))
        columns = top_items.ravel()

        # Ensure recommendations exclude previously seen games
        if np.asarray(exclude[rows, columns]).any():
            raise ValueError("Recommendation leakage detected.")

        # Recalculate ranking metrics from the saved recommendations
        hits = np.asarray(data.test[rows, columns]).reshape(
            len(users), max(KS)
        )

        heldout = saved["n_heldout"].to_numpy()
        for k in KS:
            matches = hits[:, :k]
            count = matches.sum(axis=1)
            discounts = 1 / np.log2(np.arange(2, k + 2))
            ideal = np.cumsum(discounts)[
                np.minimum(heldout, k) - 1
            ]

            calculated = {
                f"recall@{k}": count / heldout,
                f"precision@{k}": count / k,
                f"hit@{k}": (count > 0).astype(float),
                f"ndcg@{k}": (matches @ discounts) / ideal,
            }

            for column, values in calculated.items():
                np.testing.assert_allclose(
                    saved[column], values,
                    atol=1e-6, rtol=0,
                )

            coverage = np.unique(top_items[:, :k]).size / data.n_items
            np.testing.assert_allclose(
                coverage,
                original_comparison.loc[model, f"coverage@{k}"],
                atol=1e-6, rtol=0,
            )

        # Prepare the existing Part C evaluation format
        metric_columns = [
            f"{metric}@{k}"
            for k in KS
            for metric in ("recall", "precision", "hit", "ndcg")
        ]

        metrics = saved[["user_id"] + metric_columns].copy()
        metrics["user_id"] = metrics["user_id"].astype(str)
        metrics["model"] = model

        # Correct minor floating-point rounding differences
        for column in metric_columns:
            values = metrics[column]

            if not np.isfinite(values).all():
                raise ValueError(f"Invalid metric values in {column}")

            if (values < -1e-6).any() or (values > 1 + 1e-6).any():
                raise ValueError(f"Unexpected metric values in {column}")

            metrics[column] = values.clip(0.0, 1.0)

        recommendations = pd.DataFrame({
            "user_id": np.repeat(user_ids[users], max(KS)),
            "model": model,
            "item_id": item_ids[columns],
            "rank": np.tile(np.arange(1, max(KS) + 1), len(users)),
        })

        verification = verify_model_metrics(
            metrics,
            load_original_metrics(run_dir),
            ks=KS,
            tolerance=1e-6,
        )

        if not verification["passed"].all():
            raise ValueError(f"{model}: metric verification failed.")

        metric_frames.append(metrics)
        recommendation_frames.append(recommendations)
        verification_frames.append(verification)

        print("Player records:", len(metrics))
        print("Recommendations:", len(recommendations))
        print("Verification: PASSED")

    # Combine and export verified results
    metrics = pd.concat(metric_frames, ignore_index=True)
    recommendations = pd.concat(
        recommendation_frames, ignore_index=True
    )

    verification = pd.concat(
        verification_frames, ignore_index=True
    )

    if len(verification) != 48:
        raise ValueError("Expected 48 metric verification records.")

    comparison = generate_model_comparison(metrics, KS)
    export_evaluation_results(
        metrics,
        recommendations,
        verification,
        comparison,
        OUTPUT,
    )

    print("\nFINAL EVALUATION IMPORT COMPLETE")
    print("Player metric records:", len(metrics))
    print("Recommendation records:", len(recommendations))
    print("Verified metrics:", len(verification))
    print("Output directory:", OUTPUT)


if __name__ == "__main__":
    main()