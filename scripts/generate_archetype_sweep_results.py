# Generate dataset-specific archetype sweep tables and visualizations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
    get_result_directory,
)

from archetyperec.evaluation.archetype_analysis import (
    summarize_variance_results,
)

from archetyperec.visualization.archetype_plots import (
    plot_archetype_variance,
)

from archetyperec.visualization.training_plots import (
    save_figure,
)


# ============================================================
# CONFIGURATION
# ============================================================

TOLERANCE = 1e-6


# ============================================================
# DISPLAY SECTION HEADINGS
# ============================================================

def print_heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# LOAD SWEEP SETTINGS
# ============================================================

def load_sweep_settings(config):

    k_values = config["evaluation"]["archetypes"]["k_values"]

    if not isinstance(k_values, list) or not k_values:
        raise ValueError(
            "Archetype K values must be a nonempty list."
        )

    if any(
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 2
        for k in k_values
    ):
        raise ValueError(
            "Archetype counts must be integers of at least two."
        )

    if len(k_values) != len(set(k_values)):
        raise ValueError(
            "Duplicate archetype counts detected."
        )

    dpi = config["visualization"]["dpi"]

    if dpi <= 0:
        raise ValueError(
            "Figure DPI must be positive."
        )

    return sorted(k_values), dpi


# ============================================================
# VALIDATE REQUIRED INPUT FILES
# ============================================================

def validate_input_files(paths, k_values):

    run_dir = paths["model_dir"]
    sweep_dir = paths["sweep_dir"]

    required_files = [
        run_dir / "embeddings.npz",
        run_dir / "archetypes.npz",
        sweep_dir / "summary.csv",
    ]

    for k in k_values:

        required_files.extend(
            [
                sweep_dir / f"k{k}.npz",
                sweep_dir / f"k{k}.json",
            ]
        )

    for path in required_files:

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing sweep input: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty sweep input: {path}"
            )

    print(
        "Required sweep input files:",
        len(required_files),
    )

    print("Sweep input validation: PASSED")


# ============================================================
# LOAD ORIGINAL PLAYER EMBEDDINGS
# ============================================================

def load_user_embeddings(run_dir):

    with np.load(
        run_dir / "embeddings.npz",
        allow_pickle=False,
    ) as embeddings:

        user_factors = embeddings[
            "user_factors"
        ].astype(float)

    if user_factors.ndim != 2:
        raise ValueError(
            "Player embeddings must be two-dimensional."
        )

    if user_factors.size == 0:
        raise ValueError(
            "Player embeddings are empty."
        )

    if not np.isfinite(user_factors).all():
        raise ValueError(
            "Player embeddings contain invalid values."
        )

    return user_factors


# ============================================================
# LOAD ORIGINAL ARCHETYPE INFORMATION
# ============================================================

def load_original_archetype_information(run_dir):

    with np.load(
        run_dir / "archetypes.npz",
        allow_pickle=False,
    ) as artifacts:

        original_k = artifacts["A"].shape[0]

        original_variance = float(
            artifacts["variance_explained"]
        )

    if original_k < 2:
        raise ValueError(
            "Invalid original archetype count."
        )

    if not np.isfinite(original_variance):
        raise ValueError(
            "Invalid original explained variance."
        )

    if original_variance > 1 + TOLERANCE:
        raise ValueError(
            "Original explained variance exceeds one."
        )

    return original_k, original_variance


# ============================================================
# VALIDATE SWEEP SUMMARY
# ============================================================

def validate_sweep_summary(results, k_values):

    required_columns = {
        "k",
        "variance_explained",
        "min_share",
        "max_share",
        "max_score_corr",
        "max_top_overlap",
        "closest_pair",
        "seconds",
    }

    missing = required_columns - set(
        results.columns
    )

    if missing:
        raise ValueError(
            f"Missing sweep summary columns: {sorted(missing)}"
        )

    results = results.loc[
        results["k"].isin(k_values)
    ].copy()

    if results["k"].duplicated().any():
        raise ValueError(
            "Duplicate sweep configurations detected."
        )

    results = summarize_variance_results(
        results
    )

    results = results.sort_values(
        "k"
    ).reset_index(drop=True)

    if results["k"].tolist() != k_values:
        raise ValueError(
            "Sweep summary does not match configured K values."
        )

    numeric_columns = (
        "variance_explained",
        "min_share",
        "max_share",
        "max_score_corr",
        "max_top_overlap",
        "seconds",
    )

    for column in numeric_columns:

        results[column] = pd.to_numeric(
            results[column],
            errors="raise",
        )

        if not np.isfinite(
            results[column]
        ).all():
            raise ValueError(
                f"Invalid values in '{column}'."
            )

    for column in (
        "min_share",
        "max_share",
        "max_top_overlap",
    ):

        if (
            (results[column] < -TOLERANCE).any()
            or
            (results[column] > 1 + TOLERANCE).any()
        ):
            raise ValueError(
                f"Invalid proportion in '{column}'."
            )

    if (
        results["min_share"]
        > results["max_share"]
    ).any():
        raise ValueError(
            "Minimum group share exceeds maximum group share."
        )

    if (
        results["variance_explained"]
        > 1 + TOLERANCE
    ).any():
        raise ValueError(
            "Explained variance exceeds one."
        )

    if (
        results["max_score_corr"].abs()
        > 1 + TOLERANCE
    ).any():
        raise ValueError(
            "Invalid archetype score correlation."
        )

    if (results["seconds"] < 0).any():
        raise ValueError(
            "Invalid archetype fitting duration."
        )

    return results


# ============================================================
# VALIDATE AND RECONSTRUCT ARCHETYPE EMBEDDINGS
# ============================================================

def calculate_reconstruction_results(
    sweep_dir,
    user_factors,
    k,
):

    with np.load(
        sweep_dir / f"k{k}.npz",
        allow_pickle=False,
    ) as artifacts:

        archetypes = artifacts["A"].astype(float)

        weights = artifacts["S"].astype(float)

        center = artifacts["center"].astype(float)

        variance = float(
            artifacts["variance_explained"]
        )

    n_users, n_dimensions = user_factors.shape

    if archetypes.shape != (
        k,
        n_dimensions,
    ):
        raise ValueError(
            f"Invalid archetype dimensions for K={k}."
        )

    if weights.shape != (
        n_users,
        k,
    ):
        raise ValueError(
            f"Invalid membership dimensions for K={k}."
        )

    if center.shape != (n_dimensions,):
        raise ValueError(
            f"Invalid center dimensions for K={k}."
        )

    for values in (
        archetypes,
        weights,
        center,
    ):

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid archetype artifact values for K={k}."
            )

    if not np.isfinite(variance):
        raise ValueError(
            f"Invalid explained variance for K={k}."
        )

    if variance > 1 + TOLERANCE:
        raise ValueError(
            f"Explained variance exceeds one for K={k}."
        )

    if (weights < -TOLERANCE).any():
        raise ValueError(
            f"Negative membership weights for K={k}."
        )

    if not np.allclose(
        weights.sum(axis=1),
        1.0,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            f"Membership weights do not sum to one for K={k}."
        )

    # Reconstruct the original player embeddings.

    reconstructed = (
        weights @ archetypes + center
    )

    residuals = (
        user_factors - reconstructed
    )

    errors = np.linalg.norm(
        residuals,
        axis=1,
    )

    rss = np.sum(
        residuals ** 2
    )

    centered = (
        user_factors
        - user_factors.mean(axis=0)
    )

    total_variance = np.sum(
        centered ** 2
    )

    if total_variance <= 0:
        raise ValueError(
            "Player embeddings have no measurable variance."
        )

    recomputed = (
        1 - rss / total_variance
    )

    if not np.isclose(
        variance,
        recomputed,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            f"Variance mismatch for K={k}: "
            f"stored={variance}, recomputed={recomputed}"
        )

    mean_error = float(
        errors.mean()
    )

    print(f"K={k} reconstruction: PASSED")

    return (
        variance,
        recomputed,
        mean_error,
    )


# ============================================================
# LOAD FULL-PRECISION SWEEP RESULTS
# ============================================================

def load_sweep_results(paths, k_values):

    sweep_dir = paths["sweep_dir"]
    run_dir = paths["model_dir"]

    results = pd.read_csv(
        sweep_dir / "summary.csv"
    )

    results = validate_sweep_summary(
        results,
        k_values,
    )

    user_factors = load_user_embeddings(
        run_dir
    )

    stored_variances = []
    recomputed_variances = []
    reconstruction_errors = []

    for k in k_values:

        (
            variance,
            recomputed,
            mean_error,
        ) = calculate_reconstruction_results(
            sweep_dir,
            user_factors,
            k,
        )

        stored_variances.append(
            variance
        )

        recomputed_variances.append(
            recomputed
        )

        reconstruction_errors.append(
            mean_error
        )

    # Replace rounded summary values with full precision.

    results["variance_explained"] = (
        stored_variances
    )

    results["recomputed_variance"] = (
        recomputed_variances
    )

    results["mean_reconstruction_error"] = (
        reconstruction_errors
    )

    results["variance_gain_pp"] = (
        results["variance_explained"]
        .diff()
        .mul(100)
        .fillna(0)
    )

    return results


# ============================================================
# VERIFY ORIGINAL ARCHETYPE VARIANCE
# ============================================================

def verify_reference_variance(results, run_dir):

    original_k, original_variance = (
        load_original_archetype_information(
            run_dir
        )
    )

    reference = results.loc[
        results["k"] == original_k,
        "variance_explained",
    ]

    print("\nOriginal archetype count:", original_k)
    print("Original variance:", original_variance)

    if reference.empty:

        print(
            "Reference comparison skipped: "
            "original archetype count is not in the sweep."
        )

        return

    refitted_variance = float(
        reference.iloc[0]
    )

    difference = abs(
        original_variance - refitted_variance
    )

    print("Refitted variance:", refitted_variance)
    print("Absolute difference:", difference)

    if difference > TOLERANCE:
        raise ValueError(
            "Reference archetype variance does not match "
            "the original model."
        )

    print("Reference variance: PASSED")


# ============================================================
# PLOT ARCHETYPE REDUNDANCY
# ============================================================

def plot_archetype_redundancy(
    results,
    output_dir,
    dpi,
):

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    k_values = results["k"].tolist()

    # Closest-pair score correlation.

    axes[0].plot(
        results["k"],
        results["max_score_corr"],
        marker="o",
        linewidth=2,
        color="#3498DB",
    )

    axes[0].set_title(
        "Closest-Pair Score Correlation"
    )

    axes[0].set_xlabel(
        "Number of Archetypes"
    )

    axes[0].set_ylabel(
        "Score Correlation"
    )

    axes[0].set_ylim(-1.05, 1.05)

    axes[0].set_xticks(
        k_values
    )

    # Top-game overlap.

    axes[1].plot(
        results["k"],
        results["max_top_overlap"] * 100,
        marker="o",
        linewidth=2,
        color="#E67E22",
    )

    axes[1].set_title(
        "Closest-Pair Top-Game Overlap"
    )

    axes[1].set_xlabel(
        "Number of Archetypes"
    )

    axes[1].set_ylabel(
        "Top-Game Overlap (%)"
    )

    axes[1].set_ylim(0, 110)

    axes[1].set_xticks(
        k_values
    )

    fig.suptitle(
        "Archetype Redundancy Across K",
        fontsize=15,
        fontweight="bold",
    )

    sns.despine(fig=fig)

    return save_figure(
        fig,
        output_dir / "archetype_redundancy.png",
        dpi=dpi,
    )


# ============================================================
# PLOT PLAYER GROUP BALANCE
# ============================================================

def plot_archetype_group_balance(
    results,
    output_dir,
    dpi,
):

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    x = np.arange(len(results))

    width = 0.35

    ax.bar(
        x - width / 2,
        results["min_share"] * 100,
        width,
        label="Smallest Group",
        color="#3498DB",
    )

    ax.bar(
        x + width / 2,
        results["max_share"] * 100,
        width,
        label="Largest Group",
        color="#2E8B57",
    )

    ax.set_title(
        "Dominant Archetype Group Balance",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Number of Archetypes"
    )

    ax.set_ylabel(
        "Share of Players (%)"
    )

    ax.set_xticks(
        x,
        results["k"].astype(str),
    )

    ax.set_ylim(
        0,
        max(
            1,
            results["max_share"].max() * 120,
        ),
    )

    ax.legend()

    sns.despine(ax=ax)

    return save_figure(
        fig,
        output_dir / "archetype_group_balance.png",
        dpi=dpi,
    )


# ============================================================
# EXPORT SWEEP RESULTS
# ============================================================

def export_sweep_results(
    results,
    output_dir,
    dpi,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    variance_columns = [
        "k",
        "variance_explained",
        "recomputed_variance",
        "mean_reconstruction_error",
    ]

    # Export full-precision variance results.

    results[variance_columns].to_csv(
        output_dir / "archetype_variance.csv",
        index=False,
    )

    # Export the complete sweep summary.

    results.to_csv(
        output_dir / "archetype_sweep_summary.csv",
        index=False,
    )

    # Generate the variance visualization.

    plot_archetype_variance(
        results,
        output_dir / "archetype_variance.png",
        dpi=dpi,
    )

    # Generate redundancy and group balance visualizations.

    plot_archetype_redundancy(
        results,
        output_dir,
        dpi,
    )

    plot_archetype_group_balance(
        results,
        output_dir,
        dpi,
    )

# ============================================================
# VERIFY GENERATED OUTPUTS
# ============================================================
def validate_output_files(output_dir):
    expected_files = (
        "archetype_variance.csv",
        "archetype_sweep_summary.csv",
        "archetype_variance.png",
        "archetype_redundancy.png",
        "archetype_group_balance.png",
    )

    print_heading(
        "GENERATED OUTPUTS"
    )

    for filename in expected_files:
        path = output_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing sweep output: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty sweep output: {path}"
            )

        print(f"{filename}: PASSED")

    return len(expected_files)

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    # Load dataset-specific configuration.
    args, config, paths = parse_dataset_arguments(
        "Generate dataset-specific archetype sweep results."
    )

    # Prevent unverified real-data execution.
    if args.dataset not in ("synthetic", "full"):
        raise ValueError(
            "Real-data archetype sweep results require "
            "verified model artifacts and evaluation splits."
        )

    k_values, dpi = load_sweep_settings(
        config
    )

    output_dir = get_result_directory(
        paths,
        "archetypes",
    )

    print_heading(
        "ARCHETYPE SWEEP RESULTS"
    )

    print("Dataset:", paths["dataset"])
    print("Run prefix:", paths["run_prefix"])
    print("Model directory:", paths["model_dir"])
    print("Sweep directory:", paths["sweep_dir"])
    print("Output directory:", output_dir)
    print("Archetype counts:", k_values)
    print("Figure DPI:", dpi)

    # Verify all required sweep inputs.
    validate_input_files(
        paths,
        k_values,
    )

    # Load and validate full-precision results.
    results = load_sweep_results(
        paths,
        k_values,
    )

    # Compare against the original fitted archetypes.
    verify_reference_variance(
        results,
        paths["model_dir"],
    )

    # Export tables and visualizations.
    export_sweep_results(
        results,
        output_dir,
        dpi,
    )

    generated_count = validate_output_files(
        output_dir
    )

    print_heading(
        "FULL SWEEP SUMMARY"
    )

    print(
        results.to_string(index=False)
    )

    print("\nDataset:", paths["dataset"])
    print("Verified configurations:", len(results))
    print("Verified output files:", generated_count)
    print("Output directory:", output_dir)

    print_heading(
        "ARCHETYPE SWEEP RESULTS COMPLETE"
    )

# ============================================================
# EXECUTE THE SCRIPT
# ============================================================
if __name__ == "__main__":
    main()