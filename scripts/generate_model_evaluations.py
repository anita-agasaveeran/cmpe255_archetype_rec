# Generate verified dataset-specific cross-model evaluation inputs

import json
import pandas as pd
import yaml

from archetyperec.data.dataset import load_processed
from archetyperec.models.baselines import Popularity, ItemKNN
from archetyperec.evaluation.model_evaluation import (
    load_saved_embedding_model,
    evaluate_model_per_user,
    verify_model_metrics,
    combine_model_evaluations,
)

from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
    get_model_directory,
    resolve_project_path,
)

# ============================================================
# CONFIGURATION
# ============================================================
MODELS = (
    "popularity",
    "itemknn",
    "svd",
    "lightgcn",
)

METRICS = (
    "recall",
    "precision",
    "hit",
    "ndcg",
)

METRIC_TOLERANCE = 1e-6

# ============================================================
# VALIDATE DATASET SPLITS
# ============================================================
def validate_dataset_splits(data):
    if data.n_users <= 0:
        raise ValueError("The dataset contains no players.")

    if data.n_items <= 0:
        raise ValueError("The dataset contains no games.")

    if data.train.nnz == 0:
        raise ValueError("The training split is empty.")

    if data.val.nnz == 0:
        raise ValueError("The validation split is empty.")

    if data.test.nnz == 0:
        raise ValueError("The test split is empty.")

    # Verify that the interaction splits do not overlap.
    if data.train.multiply(data.val).nnz != 0:
        raise ValueError(
            "Training and validation interactions overlap."
        )

    if data.train.multiply(data.test).nnz != 0:
        raise ValueError(
            "Training and test interactions overlap."
        )

    if data.val.multiply(data.test).nnz != 0:
        raise ValueError(
            "Validation and test interactions overlap."
        )

    # Exclude training and validation interactions from recommendations.

    exclude = data.train + data.val

    if data.test.multiply(exclude).nnz != 0:
        raise ValueError(
            "Test interactions overlap excluded interactions."
        )

    return exclude

# ============================================================
# LOAD ORIGINAL MODEL CONFIGURATION
# ============================================================
def load_original_configuration(paths, evaluation_config):
    config_path = paths["model_dir"] / "config.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Saved model configuration not found: {config_path}"
        )

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Saved model configuration must be a mapping."
        )

    # Verify required configuration sections.
    for section in ("data", "model", "eval"):
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Missing saved configuration section: {section}"
            )

    # Retrieve the original evaluation settings.
    ks = tuple(config["eval"]["ks"])
    batch_users = config["eval"]["batch_users"]
    neighbors = config["model"]["knn_neighbors"]

    expected_ks = tuple(
        evaluation_config["evaluation"]["k_values"]
    )

    if ks != expected_ks:
        raise ValueError(
            "Saved model K values do not match "
            "the evaluation configuration."
        )

    if (
        not isinstance(batch_users, int)
        or isinstance(batch_users, bool)
        or batch_users <= 0
    ):
        raise ValueError(
            "Evaluation batch size must be a positive integer."
        )

    if (
        not isinstance(neighbors, int)
        or isinstance(neighbors, bool)
        or neighbors <= 0
    ):
        raise ValueError(
            "Item-kNN neighbor count must be a positive integer."
        )

    # Verify that the saved model uses the selected dataset.
    original_data_dir = resolve_project_path(
        config["data"]["processed_dir"],
        paths["project_root"],
    )

    if original_data_dir != paths["data_dir"]:
        raise ValueError(
            "Saved model dataset does not match "
            "the requested dataset."
        )

    return config, ks, batch_users, neighbors

# ============================================================
# RECONSTRUCT RECOMMENDATION MODELS
# ============================================================
def reconstruct_model(
    model_name,
    run_dir,
    data,
    neighbors,
):

    # Refit the Popularity baseline using training data only.
    if model_name == "popularity":
        model = Popularity()
        model.fit(data.train)
        print("Popularity baseline fitted.")

        return model

    # Refit Item-kNN using the original neighbor count.
    if model_name == "itemknn":
        model = ItemKNN(
            neighbors=neighbors
        )

        model.fit(data.train)
        print("Item-kNN baseline fitted.")

        return model

    # Load previously trained PureSVD and LightGCN embeddings.
    if model_name in ("svd", "lightgcn"):
        model = load_saved_embedding_model(
            run_dir,
            data.user_ids,
            data.item_ids,
            model_name,
        )

        print("Saved model embeddings loaded.")

        return model

    raise ValueError(
        f"Unsupported recommendation model: {model_name}"
    )

# ============================================================
# LOAD ORIGINAL TEST METRICS
# ============================================================
def load_original_metrics(run_dir):
    metrics_path = run_dir / "metrics.json"

    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Original metrics not found: {metrics_path}"
        )

    with metrics_path.open(encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, dict):
        raise ValueError(
            f"Invalid metrics file: {metrics_path}"
        )

    original = results.get("test")

    if not isinstance(original, dict) or not original:
        raise ValueError(
            f"Missing original test metrics: {metrics_path}"
        )

    return original

# ============================================================
# EVALUATE AND VERIFY INDIVIDUAL MODELS
# ============================================================
def evaluate_single_model(
    model_name,
    paths,
    data,
    exclude,
    ks,
    batch_users,
    neighbors,
):

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    run_dir = get_model_directory(
        paths,
        model_name,
    )

    print("Model directory:", run_dir)

    model = reconstruct_model(
        model_name,
        run_dir,
        data,
        neighbors,
    )

    # Generate per-user metrics and ranked recommendations.
    metrics, recommendations = evaluate_model_per_user(
        model,
        data.test,
        exclude,
        data.user_ids,
        data.item_ids,
        model_name=model_name,
        ks=ks,
        batch_users=batch_users,
    )

    # Load the original test metrics.
    original = load_original_metrics(
        run_dir
    )

    # Verify reconstructed metrics against the original evaluation.
    verification = verify_model_metrics(
        metrics,
        original,
        ks=ks,
        tolerance=METRIC_TOLERANCE,
    )

    print("\nMetric verification results:")
    print(
        verification.to_string(
            index=False,
            float_format=lambda value: f"{value:.10f}",
        )
    )

    expected_count = len(ks) * len(METRICS)
    if len(verification) != expected_count:
        raise RuntimeError(
            f"{model_name}: expected {expected_count} "
            "metric verification records."
        )

    # Stop if any reconstructed metric fails verification.
    if not verification["passed"].all():
        raise RuntimeError(
            f"{model_name}: reconstructed metrics "
            "do not match the original evaluation. "
            "Combined results were not exported."
        )

    print("\nPer-user records:", len(metrics))
    print(
        "Recommendation records:",
        len(recommendations),
    )

    print(
        "Verified ranking metrics:",
        len(verification),
    )

    print(f"{model_name}: VERIFICATION PASSED")

    return metrics, recommendations, verification

# ============================================================
# VALIDATE COMBINED MODEL RESULTS
# ============================================================
def validate_combined_results(
    metrics,
    recommendations,
    verification,
    ks,
):

    expected_verifications = (
        len(MODELS) * len(ks) * len(METRICS)
    )

    if len(verification) != expected_verifications:
        raise ValueError(
            f"Expected {expected_verifications} "
            "metric verification records."
        )

    if not verification["passed"].all():
        raise ValueError(
            "One or more model metrics failed verification."
        )

    # Verify that all four recommendation models are represented.
    if set(metrics["model"]) != set(MODELS):
        raise ValueError(
            "Combined metrics contain missing or unexpected models."
        )

    if set(recommendations["model"]) != set(MODELS):
        raise ValueError(
            "Combined recommendations contain missing "
            "or unexpected models."
        )

    # Verify that there are no missing values.
    if metrics.isna().any().any():
        raise ValueError(
            "Combined metrics contain missing values."
        )

    if recommendations.isna().any().any():
        raise ValueError(
            "Combined recommendations contain missing values."
        )

    # Verify that each model has one metric record per player.
    if metrics.duplicated(
        ["model", "user_id"]
    ).any():
        raise ValueError(
            "Duplicate per-user metric records detected."
        )

    # Verify that every model evaluates the same players.
    reference_users = set(
        metrics.loc[
            metrics["model"] == MODELS[0],
            "user_id",
        ]
    )

    if not reference_users:
        raise ValueError(
            "No evaluated players were found."
        )

    for model_name in MODELS:
        model_users = set(
            metrics.loc[
                metrics["model"] == model_name,
                "user_id",
            ]
        )

        if model_users != reference_users:
            raise ValueError(
                f"{model_name}: evaluated players do not match "
                "the reference model."
            )

        recommendation_users = set(
            recommendations.loc[
                recommendations["model"] == model_name,
                "user_id",
            ]
        )

        if recommendation_users != reference_users:
            raise ValueError(
                f"{model_name}: recommendation users do not "
                "match evaluated players."
            )

    # Verify the expected recommendation count.

    expected_recommendations = (
        len(reference_users)
        * len(MODELS)
        * max(ks)
    )

    if len(recommendations) != expected_recommendations:
        raise ValueError(
            f"Expected {expected_recommendations} "
            "recommendation records."
        )

    print("\nCombined result validation: PASSED")


# ============================================================
# GENERATE AGGREGATE MODEL COMPARISON
# ============================================================

def generate_model_comparison(metrics, ks):

    metric_columns = [
        f"{metric}@{k}"
        for k in ks
        for metric in METRICS
    ]

    missing_columns = [
        column
        for column in metric_columns
        if column not in metrics.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing ranking metrics: {missing_columns}"
        )

    comparison = (
        metrics.groupby("model")[metric_columns]
        .mean()
        .reset_index()
    )

    return comparison


# ============================================================
# EXPORT VERIFIED EVALUATION RESULTS
# ============================================================

def export_evaluation_results(
    metrics,
    recommendations,
    verification,
    comparison,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Export per-user evaluation metrics.

    metrics.to_parquet(
        output_dir / "per_user_metrics.parquet",
        index=False,
    )

    print("\nSaved: per_user_metrics.parquet")

    # Export ranked recommendations.

    recommendations.to_parquet(
        output_dir / "recommendations.parquet",
        index=False,
    )

    print("Saved: recommendations.parquet")

    # Export metric verification results.

    verification.to_csv(
        output_dir / "metric_verification.csv",
        index=False,
    )

    print("Saved: metric_verification.csv")

    # Export aggregate model comparison results.

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    print("Saved: model_comparison.csv")

    # Verify that all required output files exist.

    expected_files = (
        "per_user_metrics.parquet",
        "recommendations.parquet",
        "metric_verification.csv",
        "model_comparison.csv",
    )

    generated_files = []

    for filename in expected_files:

        path = output_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing evaluation output: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty evaluation output: {path}"
            )

        generated_files.append(path)

    print("\nOutput file validation: PASSED")

    return generated_files


# ============================================================
# DISPLAY FINAL EVALUATION SUMMARY
# ============================================================

def print_evaluation_summary(
    dataset,
    metrics,
    recommendations,
    verification,
    generated_files,
    output_dir,
):

    print("\n" + "=" * 65)
    print("CROSS-MODEL EVALUATION COMPLETE")
    print("=" * 65)

    print("Dataset:", dataset)

    print(
        "Models:",
        metrics["model"].nunique(),
    )

    print(
        "Unique players:",
        metrics["user_id"].nunique(),
    )

    print(
        "Per-user metric records:",
        len(metrics),
    )

    print(
        "Recommendation records:",
        len(recommendations),
    )

    print(
        "Verified metrics:",
        len(verification),
    )

    print(
        "Maximum metric difference:",
        verification["absolute_difference"].max(),
    )

    print(
        "Generated files:",
        len(generated_files),
    )

    print(
        "Output directory:",
        output_dir,
    )


# ============================================================
# MAIN EVALUATION PROCESS
# ============================================================

def main():

    # Parse and validate dataset-specific command-line arguments.

    args, evaluation_config, paths = (
        parse_dataset_arguments(
            "Generate verified cross-model evaluations."
        )
    )

    # Prevent real-data reconstruction until split compatibility
    # and model-specific configurations have been verified.

    if args.dataset != "synthetic":
        raise ValueError(
            "Real-data model reconstruction requires "
            "verified training and evaluation splits."
        )

    output_dir = paths["evaluation_dir"]

    print("=" * 65)
    print("CROSS-MODEL EVALUATION")
    print("=" * 65)

    print("Dataset:", args.dataset)
    print("Run prefix:", paths["run_prefix"])
    print("Data directory:", paths["data_dir"])
    print("Output directory:", output_dir)

    # Load the original saved model configuration.

    config, ks, batch_users, neighbors = (
        load_original_configuration(
            paths,
            evaluation_config,
        )
    )

    # Load the selected processed dataset.

    data = load_processed(
        paths["data_dir"]
    )

    print("\nPlayers:", data.n_users)
    print("Games:", data.n_items)
    print("K values:", ks)
    print("Item-kNN neighbors:", neighbors)
    print("Evaluation batch size:", batch_users)

    # Validate training, validation and test interactions.

    exclude = validate_dataset_splits(data)

    print("\nTraining interactions:", data.train.nnz)
    print("Validation interactions:", data.val.nnz)
    print("Test interactions:", data.test.nnz)
    print("\nDataset validation: PASSED")

    # Initialize model evaluation storage.

    metric_frames = []
    recommendation_frames = []
    verification_frames = []

    # Evaluate and verify all four recommendation models.

    for model_name in MODELS:

        metrics, recommendations, verification = (
            evaluate_single_model(
                model_name,
                paths,
                data,
                exclude,
                ks,
                batch_users,
                neighbors,
            )
        )

        metric_frames.append(metrics)
        recommendation_frames.append(recommendations)
        verification_frames.append(verification)

    # Combine verified model evaluations.

    print("\n" + "=" * 65)
    print("COMBINING MODEL RESULTS")
    print("=" * 65)

    metrics, recommendations = (
        combine_model_evaluations(
            metric_frames,
            recommendation_frames,
            ks=ks,
        )
    )

    verification = pd.concat(
        verification_frames,
        ignore_index=True,
    )

    # Validate the combined evaluation results.

    validate_combined_results(
        metrics,
        recommendations,
        verification,
        ks,
    )

    print("\nPer-user records by model:")

    print(
        metrics.groupby("model").size()
    )

    print("\nRecommendation records by model:")

    print(
        recommendations.groupby("model").size()
    )

    # Generate aggregate model comparison results.

    comparison = generate_model_comparison(
        metrics,
        ks,
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # Export all verified evaluation results.
    generated_files = export_evaluation_results(
        metrics,
        recommendations,
        verification,
        comparison,
        output_dir,
    )

    # Display the final evaluation summary.
    print_evaluation_summary(
        args.dataset,
        metrics,
        recommendations,
        verification,
        generated_files,
        output_dir,
    )

# ============================================================
# EXECUTE THE EVALUATION SCRIPT
# ============================================================

if __name__ == "__main__":
    main()