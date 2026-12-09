# Generate dataset-specific cross-model experimental results

import numpy as np
import pandas as pd

from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
    get_result_directory,
)

from archetyperec.evaluation.ranking_metrics import (
    validate_per_user_metrics,
)

from archetyperec.evaluation.statistical_tests import (
    export_statistical_results,
)

from archetyperec.evaluation.segment_analysis import (
    build_user_segments,
    assign_dominant_archetypes,
    export_segment_results,
)

from archetyperec.evaluation.beyond_accuracy import (
    validate_recommendations,
    calculate_training_popularity,
    assign_long_tail_items,
    build_item_feature_matrix,
    export_beyond_accuracy_results,
)

from archetyperec.evaluation.failure_analysis import (
    export_failure_results,
)

from archetyperec.visualization.metric_plots import (
    generate_confidence_interval_plots,
)

from archetyperec.visualization.segment_plots import (
    generate_segment_plots,
)

from archetyperec.visualization.beyond_accuracy_plots import (
    generate_beyond_accuracy_plots,
)

from archetyperec.visualization.failure_plots import (
    generate_failure_plots,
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
# DISPLAY SECTION HEADINGS
# ============================================================
def print_heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

# ============================================================
# LOAD EVALUATION SETTINGS
# ============================================================
def load_evaluation_settings(config):
    evaluation = config["evaluation"]
    ks = tuple(evaluation["k_values"])

    if ks != (10, 20, 50):
        raise ValueError(
            "Expected ranking K values of 10, 20 and 50."
        )

    configured_models = tuple(
        evaluation["models"]
    )

    if set(configured_models) != set(MODELS):
        raise ValueError(
            "Evaluation configuration must include "
            "all four recommendation models."
        )

    configured_metrics = tuple(
        evaluation["metrics"]
    )

    if set(configured_metrics) != set(METRICS):
        raise ValueError(
            "Evaluation configuration must include "
            "recall, precision, hit and ndcg."
        )

    primary_metric = evaluation["primary_metric"]
    valid_metrics = {
        f"{metric}@{k}"
        for metric in METRICS
        for k in ks
    }

    if primary_metric not in valid_metrics:
        raise ValueError(
            f"Unsupported primary metric: {primary_metric}"
        )

    primary_k = int(
        primary_metric.rsplit("@", 1)[1]
    )

    confidence = evaluation.get(
        "confidence_intervals", {}
    )

    statistics = evaluation.get(
        "statistical_tests", {}
    )

    segments = evaluation.get(
        "user_segments", {}
    )

    beyond = evaluation.get(
        "beyond_accuracy", {}
    )

    # Preserve the existing statistical methodology.
    reference_model = statistics.get(
        "reference_model", "lightgcn"
    )

    if reference_model != "lightgcn":
        raise ValueError(
            "The reference model must be LightGCN."
        )

    if statistics.get("method", "wilcoxon") != "wilcoxon":
        raise ValueError(
            "Only Wilcoxon statistical tests are supported."
        )

    if statistics.get(
        "multiple_testing_correction", "holm"
    ) != "holm":
        raise ValueError(
            "Only Holm multiple-testing correction is supported."
        )

    settings = {
        "ks": ks,
        "primary_metric": primary_metric,
        "primary_k": primary_k,
        "random_seed": evaluation["random_seed"],
        "dpi": config["visualization"]["dpi"],

        "confidence_level": confidence.get(
            "confidence_level", 0.95
        ),

        "bootstrap_samples": confidence.get(
            "bootstrap_samples", 2000
        ),

        "significance_level": statistics.get(
            "significance_level", 0.05
        ),

        "alternative": statistics.get(
            "alternative", "two-sided"
        ),

        "reference_model": reference_model,

        "baseline_models": tuple(
            model
            for model in MODELS
            if model != reference_model
        ),

        "light_max_quantile": segments.get(
            "light_max_quantile", 0.25
        ),

        "heavy_min_quantile": segments.get(
            "heavy_min_quantile", 0.75
        ),

        "niche_max_quantile": segments.get(
            "niche_max_quantile", 0.25
        ),

        "mainstream_min_quantile": segments.get(
            "mainstream_min_quantile", 0.75
        ),

        "long_tail_quantile": beyond.get(
            "long_tail_quantile", 0.80
        ),

        "personalization_sample_size": beyond.get(
            "personalization_sample_size", 1000
        ),
    }

    # Validate numeric evaluation settings.
    if not 0 < settings["confidence_level"] < 1:
        raise ValueError(
            "Confidence level must be between zero and one."
        )

    if not 0 < settings["significance_level"] < 1:
        raise ValueError(
            "Significance level must be between zero and one."
        )

    if settings["bootstrap_samples"] <= 0:
        raise ValueError(
            "Bootstrap sample count must be positive."
        )

    if settings["personalization_sample_size"] <= 0:
        raise ValueError(
            "Personalization sample size must be positive."
        )

    if settings["dpi"] <= 0:
        raise ValueError(
            "Figure DPI must be positive."
        )

    if settings["alternative"] not in (
        "two-sided",
        "greater",
        "less",
    ):
        raise ValueError(
            "Unsupported statistical test alternative."
        )

    return settings

# ============================================================
# VALIDATE REQUIRED INPUT FILES
# ============================================================
def validate_input_files(paths):
    required_files = (
        paths["evaluation_dir"] / "per_user_metrics.parquet",
        paths["evaluation_dir"] / "recommendations.parquet",
        paths["evaluation_dir"] / "metric_verification.csv",
        paths["evaluation_dir"] / "model_comparison.csv",
        paths["interactions_path"],
        paths["items_path"],
        paths["model_dir"] / "ids.npz",
        paths["model_dir"] / "archetypes.npz",
    )

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required evaluation input not found: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Required evaluation input is empty: {path}"
            )

    print(
        "Required analysis input files:",
        len(required_files),
    )

    return required_files

# ============================================================
# STANDARDIZE DATA IDENTIFIERS
# ============================================================
def standardize_identifiers(frame, columns, name):
    frame = frame.copy()
    for column in columns:
        if column not in frame.columns:
            raise ValueError(
                f"{name}: missing column '{column}'."
            )

        if frame[column].isna().any():
            raise ValueError(
                f"{name}: missing identifiers in '{column}'."
            )

        frame[column] = frame[column].astype(str)
        if frame[column].str.strip().eq("").any():
            raise ValueError(
                f"{name}: empty identifiers in '{column}'."
            )

    return frame

# ============================================================
# VALIDATE ORIGINAL METRIC VERIFICATION
# ============================================================
def validate_metric_verification(
    verification,
    metrics,
    ks,
):

    required_columns = {
        "model",
        "metric",
        "original",
        "reconstructed",
        "absolute_difference",
        "passed",
    }

    missing = required_columns - set(
        verification.columns
    )

    if missing:
        raise ValueError(
            f"Missing metric verification columns: {missing}"
        )

    expected_pairs = {
        (model, f"{metric}@{k}")
        for model in MODELS
        for metric in METRICS
        for k in ks
    }

    actual_pairs = set(
        zip(
            verification["model"],
            verification["metric"],
        )
    )

    if (
        actual_pairs != expected_pairs
        or len(verification) != len(expected_pairs)
    ):
        raise ValueError(
            "Metric verification records do not match "
            "the expected model and metric combinations."
        )

    # Handle Boolean values consistently when reading CSV files.
    passed = (
        verification["passed"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not passed.eq("true").all():
        raise ValueError(
            "Original metric verification failed."
        )

    numeric_columns = (
        "original",
        "reconstructed",
        "absolute_difference",
    )

    for column in numeric_columns:
        values = pd.to_numeric(
            verification[column],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid verification values in '{column}'."
            )

    differences = verification[
        "absolute_difference"
    ].astype(float)

    if (
        (differences < 0).any()
        or (differences > METRIC_TOLERANCE).any()
    ):
        raise ValueError(
            "Metric verification exceeds the allowed tolerance."
        )

    # Recalculate the original verification differences.
    calculated = np.abs(
        verification["original"].astype(float)
        - verification["reconstructed"].astype(float)
    )

    if not np.allclose(
        calculated,
        differences,
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "Stored metric differences are inconsistent."
        )

    # Verify that per-user metrics reproduce the saved results.
    metric_columns = [
        f"{metric}@{k}"
        for k in ks
        for metric in METRICS
    ]

    reconstructed = (
        metrics.groupby("model")[metric_columns]
        .mean()
    )

    for row in verification.itertuples(index=False):
        actual = reconstructed.loc[
            row.model,
            row.metric,
        ]

        if not np.isclose(
            actual,
            float(row.reconstructed),
            atol=METRIC_TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"{row.model}: inconsistent "
                f"per-user metric {row.metric}."
            )

    print(
        "Verified ranking metrics:",
        len(verification),
    )

    print(
        "Maximum metric difference:",
        differences.max(),
    )

# ============================================================
# VALIDATE CROSS-MODEL CONSISTENCY
# ============================================================
def validate_cross_model_inputs(
    metrics,
    recommendations,
    interactions,
    items,
    ks,
):

    validate_per_user_metrics(
        metrics,
        ks=ks,
    )

    validate_recommendations(
        recommendations
    )

    if set(metrics["model"]) != set(MODELS):
        raise ValueError(
            "Missing or unexpected recommendation models."
        )

    if set(recommendations["model"]) != set(MODELS):
        raise ValueError(
            "Missing or unexpected recommendation lists."
        )

    # Validate dataset interaction splits.
    if "split" not in interactions.columns:
        raise ValueError(
            "The interaction dataset has no split column."
        )

    if set(interactions["split"]) != {
        "train",
        "val",
        "test",
    }:
        raise ValueError(
            "Expected training, validation and test splits."
        )

    if interactions.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            "Duplicate player-game interactions detected."
        )

    # Validate the game catalog.
    if items.empty:
        raise ValueError(
            "The game catalog is empty."
        )

    if items["item_id"].duplicated().any():
        raise ValueError(
            "Duplicate game catalog identifiers detected."
        )

    catalog_ids = set(items["item_id"])

    if not set(
        interactions["item_id"]
    ).issubset(catalog_ids):
        raise ValueError(
            "Interactions contain unknown game identifiers."
        )

    if not set(
        recommendations["item_id"]
    ).issubset(catalog_ids):
        raise ValueError(
            "Recommendations contain unknown game identifiers."
        )

    # Identify players with held-out test interactions.
    test_users = set(
        interactions.loc[
            interactions["split"] == "test",
            "user_id",
        ]
    )

    if not test_users:
        raise ValueError(
            "No players have held-out test interactions."
        )

    # Verify that every model evaluates the same test players.
    for model in MODELS:
        metric_users = set(
            metrics.loc[
                metrics["model"] == model,
                "user_id",
            ]
        )

        recommendation_users = set(
            recommendations.loc[
                recommendations["model"] == model,
                "user_id",
            ]
        )

        if metric_users != test_users:
            raise ValueError(
                f"{model}: evaluated players do not match "
                "the dataset test players."
            )

        if recommendation_users != test_users:
            raise ValueError(
                f"{model}: recommendation players do not "
                "match the dataset test players."
            )

    # Verify complete recommendation lists.
    recommendation_counts = (
        recommendations.groupby(
            ["model", "user_id"]
        ).size()
    )

    if not recommendation_counts.eq(
        max(ks)
    ).all():
        raise ValueError(
            "One or more recommendation lists "
            "have an incorrect number of games."
        )

    # Prevent training and validation games from being recommended.
    excluded = interactions.loc[
        interactions["split"].isin(
            ["train", "val"]
        ),
        ["user_id", "item_id"],
    ].drop_duplicates()

    overlap = recommendations.merge(
        excluded,
        on=["user_id", "item_id"],
        how="inner",
    )

    if not overlap.empty:
        raise ValueError(
            "Recommendations contain previously seen games."
        )

    print("Cross-model consistency: PASSED")
    print("Interaction split validation: PASSED")
    print("Recommendation leakage validation: PASSED")

# ============================================================
# LOAD VERIFIED EVALUATION INPUTS
# ============================================================
def load_inputs(paths, settings):
    validate_input_files(paths)
    input_dir = paths["evaluation_dir"]

    metrics = pd.read_parquet(
        input_dir / "per_user_metrics.parquet"
    )

    recommendations = pd.read_parquet(
        input_dir / "recommendations.parquet"
    )

    verification = pd.read_csv(
        input_dir / "metric_verification.csv"
    )

    interactions = pd.read_parquet(
        paths["interactions_path"]
    )

    # Recreate the original training split for full-data analysis.
    if paths["dataset"] == "full":
        import yaml
        from archetyperec.data.split import split_per_user
        with (paths["model_dir"] / "config.yaml").open() as file:
            run_config = yaml.safe_load(file)

        split = run_config["split"]
        interactions = split_per_user(
            interactions.drop(columns="split"),
            split["val_frac"],
            split["test_frac"],
            split["seed"],
        )

    items = pd.read_parquet(
        paths["items_path"]
    )

    # Standardize identifiers across input files.
    metrics = standardize_identifiers(
        metrics,
        ("user_id",),
        "Per-user metrics",
    )

    recommendations = standardize_identifiers(
        recommendations,
        ("user_id", "item_id"),
        "Recommendations",
    )

    interactions = standardize_identifiers(
        interactions,
        ("user_id", "item_id"),
        "Interactions",
    )

    items = standardize_identifiers(
        items,
        ("item_id",),
        "Game catalog",
    )

    # Validate individual and combined evaluation records.
    validate_cross_model_inputs(
        metrics,
        recommendations,
        interactions,
        items,
        settings["ks"],
    )

    validate_metric_verification(
        verification,
        metrics,
        settings["ks"],
    )

    # Use training interactions for player profiling.
    training = interactions.loc[
        interactions["split"] == "train"
    ].copy()

    if training.empty:
        raise ValueError(
            "Training interactions are empty."
        )

    print("\nPer-user metric records:", len(metrics))
    print("Recommendations:", len(recommendations))
    print("Training interactions:", len(training))
    print("Catalog games:", len(items))
    print("\nInput validation: PASSED")

    return (
        metrics,
        recommendations,
        interactions,
        training,
        items,
    )

# ============================================================
# BUILD PLAYER SEGMENTS
# ============================================================
def create_player_segments(
    training,
    paths,
    settings,
):

    segments = build_user_segments(
        training,
        light_max_quantile=settings[
            "light_max_quantile"
        ],
        heavy_min_quantile=settings[
            "heavy_min_quantile"
        ],
        niche_max_quantile=settings[
            "niche_max_quantile"
        ],
        mainstream_min_quantile=settings[
            "mainstream_min_quantile"
        ],
    )

    model_dir = paths["model_dir"]

    # Load LightGCN player identifiers.
    with np.load(
        model_dir / "ids.npz",
        allow_pickle=False,
    ) as ids:

        user_ids = ids["user_ids"].astype(str)

    # Load LightGCN archetype membership weights.
    with np.load(
        model_dir / "archetypes.npz",
        allow_pickle=False,
    ) as archetypes:

        weights = archetypes["S"]

    if len(user_ids) != len(set(user_ids)):
        raise ValueError(
            "Duplicate LightGCN player identifiers detected."
        )

    if weights.ndim != 2:
        raise ValueError(
            "Archetype membership weights must be two-dimensional."
        )

    if weights.shape[0] != len(user_ids):
        raise ValueError(
            "Archetype weights do not match player identifiers."
        )

    if not np.isfinite(weights).all():
        raise ValueError(
            "Archetype weights contain invalid values."
        )

    # Assign each player a dominant archetype.
    dominant = assign_dominant_archetypes(
        user_ids,
        weights,
    )

    segments = segments.merge(
        dominant,
        on="user_id",
        how="left",
        validate="one_to_one",
    )

    if segments["dominant_archetype"].isna().any():
        raise ValueError(
            "Missing dominant archetype assignments."
        )

    print("Player segments created:", len(segments))

    return segments

# ============================================================
# VALIDATE GENERATED OUTPUT FILES
# ============================================================
def validate_output_files(
    output_dir,
    filenames,
):

    generated_files = []

    for filename in filenames:
        path = output_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing analysis output: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty analysis output: {path}"
            )

        generated_files.append(path)

    return generated_files

# ============================================================
# GENERATE CONFIDENCE INTERVALS AND STATISTICAL TESTS
# ============================================================
def generate_statistics(
    metrics,
    paths,
    settings,
):

    print_heading(
        "CONFIDENCE INTERVALS AND STATISTICAL TESTS"
    )

    output_dir = get_result_directory(
        paths,
        "statistical_tests",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate bootstrap confidence intervals and Wilcoxon tests.
    export_statistical_results(
        metrics,
        output_dir,
        reference_model=settings[
            "reference_model"
        ],
        baseline_models=settings[
            "baseline_models"
        ],
        ks=settings["ks"],
        metrics=METRICS,
        confidence_level=settings[
            "confidence_level"
        ],
        significance_level=settings[
            "significance_level"
        ],
        n_bootstrap=settings[
            "bootstrap_samples"
        ],
        random_seed=settings[
            "random_seed"
        ],
        alternative=settings[
            "alternative"
        ],
    )

    # Generate ranking metric confidence interval figures.
    figure_dir = get_result_directory(
        paths,
        "model_comparison",
    )

    generate_confidence_interval_plots(
        metrics,
        figure_dir,
        ks=settings["ks"],
        confidence_level=settings[
            "confidence_level"
        ],
        n_bootstrap=settings[
            "bootstrap_samples"
        ],
        random_seed=settings[
            "random_seed"
        ],
        dpi=settings["dpi"],
    )

    validate_output_files(
        output_dir,
        (
            "confidence_intervals.csv",
            "statistical_significance.csv",
        ),
    )

    intervals = pd.read_csv(
        output_dir / "confidence_intervals.csv"
    )

    significance = pd.read_csv(
        output_dir / "statistical_significance.csv"
    )

    expected_intervals = (
        len(MODELS)
        * len(settings["ks"])
        * len(METRICS)
    )

    expected_comparisons = (
        len(settings["baseline_models"])
        * len(settings["ks"])
        * len(METRICS)
    )

    if len(intervals) != expected_intervals:
        raise ValueError(
            f"Expected {expected_intervals} "
            "confidence interval records."
        )

    if len(significance) != expected_comparisons:
        raise ValueError(
            f"Expected {expected_comparisons} "
            "statistical comparisons."
        )

    print("\nConfidence intervals:", len(intervals))
    print(
        "Statistical comparisons:",
        len(significance),
    )

    print("\nSTATISTICAL SIGNIFICANCE RESULTS")
    print(
        significance.to_string(index=False)
    )

    print("\nStatistical evaluation: PASSED")

# ============================================================
# GENERATE PLAYER SEGMENT RESULTS
# ============================================================
def generate_segments(
    metrics,
    segments,
    paths,
    settings,
):

    print_heading(
        "PLAYER SEGMENT ANALYSIS"
    )

    output_dir = get_result_directory(
        paths,
        "user_segments",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Export player segment performance tables.
    export_segment_results(
        metrics,
        segments,
        output_dir,
    )

    # Generate player segment performance figures.
    generate_segment_plots(
        metrics,
        segments,
        output_dir,
        metric=settings[
            "primary_metric"
        ],
        dpi=settings["dpi"],
    )

    validate_output_files(
        output_dir,
        (
            "user_segments.csv",
            "user_metric_distributions.csv",
            "activity_performance.csv",
            "popularity_performance.csv",
            "archetype_performance.csv",
        ),
    )

    print("\nPlayer activity distribution:")
    print(
        segments["activity_segment"].value_counts()
    )

    print("\nPlayer popularity preference distribution:")
    print(
        segments["popularity_segment"].value_counts()
    )

    print("\nDominant archetype distribution:")
    print(
        segments["dominant_archetype"].value_counts()
    )

    print("\nPlayer segment evaluation: PASSED")

# ============================================================
# GENERATE BEYOND-ACCURACY RESULTS
# ============================================================
def generate_beyond_accuracy(
    recommendations,
    interactions,
    items,
    paths,
    settings,
):

    print_heading(
        "BEYOND-ACCURACY EVALUATION"
    )

    output_dir = get_result_directory(
        paths,
        "beyond_accuracy",
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate game features using genres and tags.
    (
        item_features,
        feature_item_ids,
        feature_names,
    ) = build_item_feature_matrix(
        items,
        feature_columns=("genres", "tags"),
    )

    # Verify feature matrix dimensions.
    if item_features.shape[0] != len(items):
        raise ValueError(
            "Item feature matrix does not match the catalog."
        )

    if item_features.shape[0] != len(
        feature_item_ids
    ):
        raise ValueError(
            "Item feature rows do not match game identifiers."
        )

    if item_features.shape[1] != len(
        feature_names
    ):
        raise ValueError(
            "Item feature columns do not match feature names."
        )

    if item_features.shape[1] == 0:
        raise ValueError(
            "No usable game metadata features were found."
        )

    print("\nItem feature matrix:", item_features.shape)
    print(
        "Game identifiers:",
        len(feature_item_ids),
    )

    print(
        "Metadata features:",
        len(feature_names),
    )

    print("\nItem feature validation: PASSED")

    # Export beyond-accuracy evaluation tables.
    export_beyond_accuracy_results(
        recommendations,
        interactions,
        items["item_id"].to_numpy(),
        output_dir,
        ks=settings["ks"],
        long_tail_quantile=settings[
            "long_tail_quantile"
        ],
        personalization_sample_size=settings[
            "personalization_sample_size"
        ],
        random_seed=settings[
            "random_seed"
        ],
        item_features=item_features,
        feature_item_ids=feature_item_ids,
    )

    validate_output_files(
        output_dir,
        (
            "beyond_accuracy_metrics.csv",
            "training_item_popularity.csv",
            "recommendation_frequency.csv",
        ),
    )

    # Load generated evaluation results.
    summary = pd.read_csv(
        output_dir / "beyond_accuracy_metrics.csv"
    )

    frequency = pd.read_csv(
        output_dir / "recommendation_frequency.csv"
    )

    expected_rows = (
        len(MODELS)
        * len(settings["ks"])
    )

    if len(summary) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} "
            "beyond-accuracy comparison records."
        )

    # Generate beyond-accuracy figures.
    generate_beyond_accuracy_plots(
        summary,
        frequency,
        output_dir,
        ks=settings["ks"],
        frequency_k=settings[
            "primary_k"
        ],
        dpi=settings["dpi"],
    )

    print("\nBEYOND-ACCURACY RESULTS")
    print(
        summary.to_string(index=False)
    )

    # Verify generated result files.
    csv_files = list(
        output_dir.glob("*.csv")
    )

    png_files = list(
        output_dir.glob("*.png")
    )

    if len(csv_files) != 3:
        raise ValueError(
            "Expected three beyond-accuracy CSV files."
        )

    if len(png_files) != 7:
        raise ValueError(
            "Expected seven beyond-accuracy PNG files."
        )

    for path in csv_files + png_files:
        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty beyond-accuracy output: {path}"
            )

    print("\nGenerated CSV files:", len(csv_files))
    print("Generated PNG files:", len(png_files))
    print("\nBeyond-accuracy evaluation: PASSED")

# ============================================================
# GENERATE CROSS-MODEL FAILURE ANALYSIS
# ============================================================
def generate_cross_model_failures(
    metrics,
    recommendations,
    segments,
    interactions,
    items,
    paths,
    settings,
):

    print_heading(
        "CROSS-MODEL FAILURE ANALYSIS"
    )

    # Preserve separate LightGCN-only failure results.
    output_dir = get_result_directory(
        paths,
        "failure_cases",
        cross_model=True,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Calculate game popularity using training interactions only.
    popularity = calculate_training_popularity(
        interactions,
        items["item_id"].to_numpy(),
    )

    popularity = assign_long_tail_items(
        popularity,
        long_tail_quantile=settings[
            "long_tail_quantile"
        ],
    )

    # Export failure analysis tables for every model.
    export_failure_results(
        metrics,
        segments,
        output_dir,
        recommendations=recommendations,
        item_popularity=popularity,
        ks=settings["ks"],
        primary_k=settings[
            "primary_k"
        ],
    )

    # Generate cross-model failure analysis figures.
    generate_failure_plots(
        output_dir,
        primary_k=settings[
            "primary_k"
        ],
        dpi=settings["dpi"],
    )

    validate_output_files(
        output_dir,
        (
            "failure_rates.csv",
            "success_vs_failure.csv",
            "activity_failure_rates.csv",
            "popularity_failure_rates.csv",
            "archetype_failure_rates.csv",
            "light_player_failures.csv",
        ),
    )

    failure_rates = pd.read_csv(
        output_dir / "failure_rates.csv"
    )

    print("\nCROSS-MODEL FAILURE RATES")
    print(
        failure_rates.to_string(index=False)
    )

    print("\nCross-model failure evaluation: PASSED")

# ============================================================
# SAVE REUSABLE PLAYER SEGMENTS
# ============================================================
def save_player_segments(
    segments,
    paths,
):

    output_path = (
        paths["evaluation_dir"]
        / "user_segments.parquet"
    )

    segments.to_parquet(
        output_path,
        index=False,
    )

    if not output_path.is_file():
        raise FileNotFoundError(
            "Player segment export was not created."
        )

    if output_path.stat().st_size == 0:
        raise ValueError(
            "Player segment export is empty."
        )

    print("\nSaved:", output_path)

    return output_path

# ============================================================
# DISPLAY DATASET-SPECIFIC RESULTS INVENTORY
# ============================================================
def print_results_inventory(paths):
    print_heading(
        "DATASET-SPECIFIC RESULTS INVENTORY"
    )

    categories = (
        "statistical_tests",
        "model_comparison",
        "user_segments",
        "beyond_accuracy",
        "failure_cases",
    )

    total_png = 0
    total_csv = 0

    for category in categories:
        directory = get_result_directory(
            paths,
            category,
            cross_model=(
                category == "failure_cases"
            ),
        )

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Missing results directory: {directory}"
            )

        png_files = list(
            directory.glob("*.png")
        )

        csv_files = list(
            directory.glob("*.csv")
        )

        for path in png_files + csv_files:
            if path.stat().st_size == 0:
                raise ValueError(
                    f"Empty result file: {path}"
                )

        total_png += len(png_files)
        total_csv += len(csv_files)

        print(
            f"{category:<28}"
            f"PNG: {len(png_files):>3}    "
            f"CSV: {len(csv_files):>3}"
        )

    print("\nDataset:", paths["dataset"])
    print("Total PNG files:", total_png)
    print("Total CSV files:", total_csv)

    return {
        "png_files": total_png,
        "csv_files": total_csv,
    }

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():

    # Parse and validate dataset-specific command-line arguments.
    args, config, paths = (
        parse_dataset_arguments(
            "Generate dataset-specific cross-model analysis."
        )
    )

    # Allow verified synthetic and final full-data evaluations.
    if args.dataset not in ("synthetic", "full"):
        raise ValueError(
            "Only synthetic and verified full-data "
            "evaluations are supported."
        )

    settings = load_evaluation_settings(
        config
    )

    print_heading(
        "PART C CROSS-MODEL EXPERIMENTAL EVALUATION"
    )

    print("Dataset:", paths["dataset"])
    print("Run prefix:", paths["run_prefix"])
    print("Input directory:", paths["evaluation_dir"])
    print("Model directory:", paths["model_dir"])
    print("Data directory:", paths["data_dir"])
    print("Results directory:", paths["results"])
    print("K values:", settings["ks"])
    print("Primary metric:", settings["primary_metric"])

    # Load verified evaluation data.
    (
        metrics,
        recommendations,
        interactions,
        training,
        items,
    ) = load_inputs(
        paths,
        settings,
    )

    # Create reusable player segments.
    segments = create_player_segments(
        training,
        paths,
        settings,
    )

    # Verify that every evaluated player has segment information.
    missing_users = (
        set(metrics["user_id"])
        - set(segments["user_id"])
    )

    if missing_users:
        raise ValueError(
            f"{len(missing_users)} evaluated players "
            "have no segment information."
        )

    # Generate confidence intervals and statistical tests.
    generate_statistics(
        metrics,
        paths,
        settings,
    )

    # Generate player segment analysis.
    generate_segments(
        metrics,
        segments,
        paths,
        settings,
    )

    # Generate beyond-accuracy analysis.
    generate_beyond_accuracy(
        recommendations,
        interactions,
        items,
        paths,
        settings,
    )

    # Generate cross-model failure analysis.
    generate_cross_model_failures(
        metrics,
        recommendations,
        segments,
        interactions,
        items,
        paths,
        settings,
    )

    # Save reusable player segment information.
    save_player_segments(
        segments,
        paths,
    )

    # Display dataset-specific result files.
    print_results_inventory(
        paths
    )

    print_heading(
        "CROSS-MODEL EXPERIMENTAL EVALUATION COMPLETE"
    )

    print("Dataset:", args.dataset)
    print("Models evaluated:", len(MODELS))
    print("Players evaluated:", metrics["user_id"].nunique())
    print("Primary metric:", settings["primary_metric"])
    print("All cross-model analysis stages: PASSED")

# ============================================================
# EXECUTE THE SCRIPT
# ============================================================
if __name__ == "__main__":
    main()