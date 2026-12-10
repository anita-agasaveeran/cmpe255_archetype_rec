# Verify dataset-specific cross-model experimental results

import numpy as np
import pandas as pd

from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
    get_result_directory,
)

# ============================================================
# CONFIGURATION
# ============================================================
TOLERANCE = 1e-6
MODELS = (
    "popularity",
    "itemknn",
    "svd",
    "lightgcn",
)

RESULT_CATEGORIES = (
    "training",
    "model_comparison",
    "statistical_tests",
    "user_segments",
    "beyond_accuracy",
    "archetypes",
    "clustering",
    "dimensionality_reduction",
    "tensorboard",
    "failure_cases",
)

# ============================================================
# DISPLAY SECTION HEADINGS
# ============================================================
def print_heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

# ============================================================
# LOAD VERIFICATION SETTINGS
# ============================================================
def load_verification_settings(config):
    evaluation = config["evaluation"]
    models = tuple(
        evaluation["models"]
    )

    ks = tuple(
        evaluation["k_values"]
    )

    if (
        set(models) != set(MODELS)
        or len(models) != len(MODELS)
    ):
        raise ValueError(
            "Configured models do not match "
            "the required comparison models."
        )

    if not ks:
        raise ValueError(
            "Ranking K values cannot be empty."
        )

    if any(
        isinstance(k, bool)
        or not isinstance(k, int)
        or k <= 0
        for k in ks
    ):
        raise ValueError(
            "Ranking K values must be positive integers."
        )

    if len(ks) != len(set(ks)):
        raise ValueError(
            "Duplicate ranking K values detected."
        )

    return models, tuple(sorted(ks))

# ============================================================
# VALIDATE REQUIRED INPUT FILES
# ============================================================
def validate_input_files(paths):
    comparison_path = paths["comparison_path"]
    beyond_path = (
        get_result_directory(
            paths,
            "beyond_accuracy",
        )
        / "beyond_accuracy_metrics.csv"
    )

    failure_path = (
        get_result_directory(
            paths,
            "failure_cases",
            cross_model=True,
        )
        / "failure_rates.csv"
    )

    required_files = (
        comparison_path,
        beyond_path,
        failure_path,
    )

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing verification input: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty verification input: {path}"
            )

    print("Required verification inputs:", len(required_files))
    print("Input file validation: PASSED")

    return required_files

# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================
def require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing columns in {name}: "
            f"{sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            f"{name} contains no results."
        )

# ============================================================
# VALIDATE NUMERICAL METRICS
# ============================================================
def validate_metric_values(frame, columns, name):
    for column in columns:
        values = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid values in {name}: {column}"
            )

        if (
            (values < -TOLERANCE).any()
            or
            (values > 1 + TOLERANCE).any()
        ):
            raise ValueError(
                f"Metric outside valid range in "
                f"{name}: {column}"
            )

        frame[column] = values

# ============================================================
# VALIDATE INTEGER COUNTS
# ============================================================
def validate_integer_counts(frame, columns):
    for column in columns:
        values = pd.to_numeric(
            frame[column],
            errors="raise",
        ).to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid count values: {column}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative count values: {column}"
            )

        if not np.equal(
            values,
            np.floor(values),
        ).all():
            raise ValueError(
                f"Noninteger count values: {column}"
            )

        frame[column] = values.astype(np.int64)

# ============================================================
# VERIFY MODEL AND K COMBINATIONS
# ============================================================
def verify_combinations(
    frame,
    models,
    ks,
    name,
):

    require_columns(
        frame,
        ("model", "k"),
        name,
    )

    validate_integer_counts(
        frame,
        ("k",),
    )

    expected = {
        (model, k)
        for model in models
        for k in ks
    }

    actual = set(
        zip(
            frame["model"],
            frame["k"],
        )
    )

    if actual != expected:
        missing = expected - actual
        unexpected = actual - expected

        raise ValueError(
            f"Incorrect model and K combinations in {name}. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )

    if len(frame) != len(expected):
        raise ValueError(
            f"Incorrect result count in {name}."
        )

    if frame.duplicated(
        ["model", "k"]
    ).any():
        raise ValueError(
            f"Duplicate model and K combinations in {name}."
        )

# ============================================================
# LOAD AND VALIDATE EXPERIMENTAL RESULTS
# ============================================================
def load_results(paths, models, ks):
    (
        comparison_path,
        beyond_path,
        failure_path,
    ) = validate_input_files(paths)

    original = pd.read_csv(
        comparison_path
    )

    beyond = pd.read_csv(
        beyond_path
    )

    failures = pd.read_csv(
        failure_path
    )

    # Validate the original model comparison.
    metric_columns = [
        f"{metric}@{k}"
        for metric in ("coverage", "hit")
        for k in ks
    ]

    require_columns(
        original,
        ["model"] + metric_columns,
        "original model comparison",
    )

    if original["model"].duplicated().any():
        raise ValueError(
            "Duplicate models in original comparison."
        )

    if set(original["model"]) != set(models):
        raise ValueError(
            "Original comparison contains incorrect models."
        )

    validate_metric_values(
        original,
        metric_columns,
        "original model comparison",
    )

    # Validate beyond-accuracy results.
    require_columns(
        beyond,
        ("model", "k", "coverage"),
        "beyond-accuracy results",
    )

    verify_combinations(
        beyond,
        models,
        ks,
        "beyond-accuracy results",
    )

    validate_metric_values(
        beyond,
        ("coverage",),
        "beyond-accuracy results",
    )

    # Validate recommendation failure results.
    require_columns(
        failures,
        (
            "model",
            "k",
            "failure_rate",
            "n_users",
            "n_failures",
            "n_successes",
        ),
        "failure results",
    )

    verify_combinations(
        failures,
        models,
        ks,
        "failure results",
    )

    validate_metric_values(
        failures,
        ("failure_rate",),
        "failure results",
    )

    validate_integer_counts(
        failures,
        (
            "n_users",
            "n_failures",
            "n_successes",
        ),
    )

    original = original.set_index("model")

    print("Original comparison models:", len(original))
    print("Beyond-accuracy result rows:", len(beyond))
    print("Failure result rows:", len(failures))
    print("Experimental result validation: PASSED")

    return original, beyond, failures

# ============================================================
# VERIFY CATALOG COVERAGE
# ============================================================
def verify_coverage(
    original,
    beyond,
    models,
    ks,
):

    print_heading(
        "CATALOG COVERAGE VERIFICATION"
    )

    verify_combinations(
        beyond,
        models,
        ks,
        "beyond-accuracy results",
    )

    passed = 0

    for row in beyond.itertuples():
        expected = float(
            original.loc[
                row.model,
                f"coverage@{row.k}",
            ]
        )

        actual = float(
            row.coverage
        )

        if not np.isclose(
            expected,
            actual,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Coverage mismatch: "
                f"{row.model}, K={row.k}, "
                f"expected={expected}, actual={actual}"
            )

        passed += 1

        print(
            f"{row.model:12} "
            f"coverage@{row.k}: PASSED"
        )

    print("\nCoverage checks passed:", passed)

    return passed

# ============================================================
# VERIFY RECOMMENDATION FAILURE RATES
# ============================================================
def verify_failure_rates(
    original,
    failures,
    models,
    ks,
):

    print_heading(
        "FAILURE RATE VERIFICATION"
    )

    verify_combinations(
        failures,
        models,
        ks,
        "failure results",
    )

    passed = 0

    # All models must evaluate the same number of players.
    if failures["n_users"].nunique() != 1:
        raise ValueError(
            "Failure results contain inconsistent "
            "player counts."
        )

    for row in failures.itertuples():
        expected = 1 - float(
            original.loc[
                row.model,
                f"hit@{row.k}",
            ]
        )

        actual = float(
            row.failure_rate
        )

        if not np.isclose(
            expected,
            actual,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Failure rate mismatch: "
                f"{row.model}, K={row.k}, "
                f"expected={expected}, actual={actual}"
            )

        if row.n_users <= 0:
            raise ValueError(
                f"Invalid player count: {row.model}"
            )

        if row.n_failures < 0:
            raise ValueError(
                f"Invalid failure count: {row.model}"
            )

        if row.n_successes < 0:
            raise ValueError(
                f"Invalid success count: {row.model}"
            )

        if (
            row.n_failures + row.n_successes
            != row.n_users
        ):
            raise ValueError(
                f"Player count mismatch: "
                f"{row.model}, K={row.k}"
            )

        recomputed_rate = (
            row.n_failures / row.n_users
        )

        if not np.isclose(
            actual,
            recomputed_rate,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Recomputed failure rate mismatch: "
                f"{row.model}, K={row.k}"
            )

        passed += 1
        print(
            f"{row.model:12} "
            f"failure@{row.k}: PASSED"
        )

    print("\nFailure rate checks passed:", passed)

    return passed

# ============================================================
# COLLECT DATASET-SPECIFIC RESULT DIRECTORIES
# ============================================================
def collect_result_directories(paths):
    directories = []

    for category in RESULT_CATEGORIES:
        directory = get_result_directory(
            paths,
            category,
        )

        if directory.is_dir():
            directories.append(directory)

        cross_model_directory = get_result_directory(
            paths,
            category,
            cross_model=True,
        )

        if cross_model_directory.is_dir():
            directories.append(
                cross_model_directory
            )

    directories = sorted(
        set(directories)
    )

    if not directories:
        raise FileNotFoundError(
            "No dataset-specific result directories found."
        )

    return directories

# ============================================================
# VERIFY REQUIRED RESULT DIRECTORIES
# ============================================================
def verify_required_result_directories(paths):
    for category in RESULT_CATEGORIES:

        # Full-data failure results use the cross-model directory.
        use_cross_model = (
            paths["dataset"] == "full"
            and category == "failure_cases"
        )

        directory = get_result_directory(
            paths,
            category,
            cross_model=use_cross_model,
        )

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Missing result directory: {directory}"
            )

        if not any(
            path.is_file()
            for path in directory.rglob("*")
        ):
            raise ValueError(
                f"Empty result directory: {directory}"
            )

    cross_model_failures = get_result_directory(
        paths,
        "failure_cases",
        cross_model=True,
    )

    if not cross_model_failures.is_dir():
        raise FileNotFoundError(
            f"Missing cross-model failure results: "
            f"{cross_model_failures}"
        )

    print("Required result directories: PASSED")

# ============================================================
# VERIFY GENERATED RESULT FILES
# ============================================================
def verify_result_files(paths):
    print_heading(
        "RESULTS FILE VERIFICATION"
    )

    verify_required_result_directories(
        paths
    )

    directories = collect_result_directories(
        paths
    )

    png_files = set()
    csv_files = set()

    for directory in directories:
        png_files.update(
            directory.rglob("*.png")
        )

        csv_files.update(
            directory.rglob("*.csv")
        )

    if not png_files:
        raise ValueError(
            "No dataset-specific PNG files found."
        )

    if not csv_files:
        raise ValueError(
            "No dataset-specific CSV files found."
        )

    all_files = png_files | csv_files
    empty_files = [
        str(path)
        for path in all_files
        if path.stat().st_size == 0
    ]

    if empty_files:
        raise ValueError(
            f"Empty result files: {empty_files}"
        )

    print("Dataset:", paths["dataset"])
    print("Result directories:", len(directories))
    print("Total PNG files:", len(png_files))
    print("Total CSV files:", len(csv_files))
    print("Empty result files: 0")
    print("\nResult file verification: PASSED")

    return len(png_files), len(csv_files)

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():

    # Load dataset-specific configuration.
    args, config, paths = parse_dataset_arguments(
        "Verify dataset-specific cross-model results."
    )

    # Allow verified synthetic and full-data results.
    if args.dataset not in ("synthetic", "full"):
        raise ValueError(
            "Only synthetic and full-data results are supported."
        )

    models, ks = load_verification_settings(
        config
    )

    print_heading(
        "CROSS-MODEL CONSISTENCY VERIFICATION"
    )

    print("Dataset:", paths["dataset"])
    print("Run prefix:", paths["run_prefix"])
    print("Models:", models)
    print("Ranking K values:", ks)
    print("Results directory:", paths["results"])

    # Load experimental results.
    original, beyond, failures = load_results(
        paths,
        models,
        ks,
    )

    # Verify catalog coverage.
    coverage_checks = verify_coverage(
        original,
        beyond,
        models,
        ks,
    )

    # Verify recommendation failure rates.
    failure_checks = verify_failure_rates(
        original,
        failures,
        models,
        ks,
    )

    # Verify dataset-specific result files.
    png_count, csv_count = verify_result_files(
        paths
    )

    expected_checks = (
        len(models) * len(ks) * 2
    )

    total_checks = (
        coverage_checks + failure_checks
    )

    if total_checks != expected_checks:
        raise ValueError(
            f"Incorrect number of consistency checks: "
            f"expected={expected_checks}, "
            f"actual={total_checks}"
        )

    # Display final verification summary.
    print_heading(
        "FINAL VERIFICATION SUMMARY"
    )

    print("Dataset:", paths["dataset"])
    print("Coverage checks:", coverage_checks)
    print("Failure rate checks:", failure_checks)
    print("Expected consistency checks:", expected_checks)
    print("Total consistency checks:", total_checks)
    print("Total PNG files:", png_count)
    print("Total CSV files:", csv_count)
    print("Empty result files: 0")
    print("\nALL CONSISTENCY CHECKS PASSED")

# ============================================================
# EXECUTE VERIFICATION SCRIPT
# ============================================================
if __name__ == "__main__":
    main()