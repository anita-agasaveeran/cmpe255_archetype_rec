# Generate a dataset-specific archetype variance sweep
# without retraining LightGCN

import hashlib
import numpy as np
import pandas as pd

from archetyperec.pipeline import refit_archetypes
from archetyperec.evaluation.dataset_config import (
    parse_dataset_arguments,
)

# ============================================================
# CONFIGURATION
# ============================================================
TOLERANCE = 1e-6
PROTECTED_FILES = (
    "archetypes.npz",
    "archetypes.json",
    "embeddings.npz",
    "ids.npz",
    "metrics.json",
    "config.yaml",
    "items.parquet",
    "seen.npz",
)

# ============================================================
# DISPLAY SECTION HEADINGS
# ============================================================
def print_heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

# ============================================================
# LOAD ARCHETYPE SWEEP SETTINGS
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

    return sorted(k_values)

# ============================================================
# PROTECT ORIGINAL MODEL ARTIFACTS
# ============================================================
def calculate_file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()

def snapshot_original_artifacts(run_dir):
    hashes = {}

    for filename in PROTECTED_FILES:

        path = run_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing original model artifact: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty original model artifact: {path}"
            )

        hashes[filename] = calculate_file_hash(path)

    return hashes


def verify_original_artifacts(
    run_dir,
    original_hashes,
):

    current_hashes = snapshot_original_artifacts(
        run_dir
    )

    for filename in PROTECTED_FILES:

        if (
            original_hashes[filename]
            != current_hashes[filename]
        ):
            raise ValueError(
                f"Original artifact changed: {filename}"
            )

        print(f"{filename}: UNCHANGED")

    print("\nOriginal artifact protection: PASSED")


# ============================================================
# LOAD ORIGINAL ARCHETYPE INFORMATION
# ============================================================

def load_original_variance(run_dir):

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
# LOAD EMBEDDING DIMENSIONS
# ============================================================

def load_embedding_dimensions(run_dir):

    with np.load(
        run_dir / "embeddings.npz",
        allow_pickle=False,
    ) as embeddings:

        user_factors = embeddings["user_factors"]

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

    return user_factors.shape


# ============================================================
# VALIDATE SWEEP RESULTS
# ============================================================

def validate_sweep_results(
    results,
    sweep_dir,
    k_values,
    n_users,
    n_dimensions,
):

    required = {
        "k",
        "variance_explained",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing sweep columns: {sorted(missing)}"
        )

    results = results.loc[
        results["k"].isin(k_values)
    ].copy()

    results = results.sort_values("k")

    if len(results) != len(k_values):
        raise ValueError(
            "Incorrect number of sweep results."
        )

    if results["k"].tolist() != k_values:
        raise ValueError(
            "Sweep results do not match configured K values."
        )

    if results["k"].duplicated().any():
        raise ValueError(
            "Duplicate sweep configurations detected."
        )

    variance = results[
        "variance_explained"
    ].to_numpy(dtype=float)

    if not np.isfinite(variance).all():
        raise ValueError(
            "Sweep contains invalid explained variance."
        )

    if (variance > 1 + TOLERANCE).any():
        raise ValueError(
            "Explained variance exceeds one."
        )

    # Verify the sweep summary file.

    summary_path = sweep_dir / "summary.csv"

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    if summary_path.stat().st_size == 0:
        raise ValueError(
            "Archetype sweep summary is empty."
        )

    # Verify the saved artifacts for every K value.

    for k in k_values:

        npz_path = sweep_dir / f"k{k}.npz"
        json_path = sweep_dir / f"k{k}.json"

        for path in (npz_path, json_path):

            if not path.is_file():
                raise FileNotFoundError(path)

            if path.stat().st_size == 0:
                raise ValueError(
                    f"Empty sweep artifact: {path}"
                )

        with np.load(
            npz_path,
            allow_pickle=False,
        ) as artifacts:

            archetypes = artifacts["A"]
            weights = artifacts["S"]
            center = artifacts["center"]

            stored_variance = float(
                artifacts["variance_explained"]
            )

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

        if not np.isfinite(archetypes).all():
            raise ValueError(
                f"Invalid archetype values for K={k}."
            )

        if not np.isfinite(weights).all():
            raise ValueError(
                f"Invalid membership weights for K={k}."
            )

        if not np.isfinite(center).all():
            raise ValueError(
                f"Invalid center values for K={k}."
            )

        if not np.isfinite(stored_variance):
            raise ValueError(
                f"Invalid stored variance for K={k}."
            )

        if stored_variance > 1 + TOLERANCE:
            raise ValueError(
                f"Stored variance exceeds one for K={k}."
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

        # Preserve full-precision explained variance.

        results.loc[
            results["k"] == k,
            "variance_explained",
        ] = stored_variance

        print(f"K={k} artifacts: PASSED")

    return results.reset_index(drop=True)


# ============================================================
# VERIFY REFERENCE ARCHETYPE VARIANCE
# ============================================================

def verify_reference_variance(
    results,
    original_k,
    original_variance,
):

    reference = results.loc[
        results["k"] == original_k,
        "variance_explained",
    ]

    if reference.empty:

        print(
            "\nReference variance comparison skipped: "
            "the original archetype count is not in the sweep."
        )

        return

    refitted_variance = float(
        reference.iloc[0]
    )

    difference = abs(
        refitted_variance - original_variance
    )

    print("\nOriginal archetype count:", original_k)
    print("Original variance:", original_variance)
    print("Refitted variance:", refitted_variance)
    print("Absolute difference:", difference)

    if difference > TOLERANCE:

        print(
            "WARNING: The refitted reference differs "
            "from the original fit."
        )

    else:

        print("Reference variance verification: PASSED")


# ============================================================
# DISPLAY SWEEP RESULTS
# ============================================================

def print_sweep_results(results):

    print_heading(
        "ARCHETYPE VARIANCE RESULTS"
    )

    columns = [
        "k",
        "variance_explained",
    ]

    if "seconds" in results.columns:
        columns.append("seconds")

    print(
        results[columns].to_string(index=False)
    )

    print("\nExplained variance percentages:")

    for row in results.itertuples():

        print(
            f"K={row.k}: "
            f"{row.variance_explained * 100:.4f}%"
        )

    best = results.loc[
        results["variance_explained"].idxmax()
    ]

    print("\nHighest observed explained variance:")

    print(
        "Archetype count:",
        int(best["k"]),
    )

    print(
        "Explained variance:",
        f"{best['variance_explained'] * 100:.4f}%",
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    # Load dataset-specific paths and configuration.

    args, config, paths = parse_dataset_arguments(
        "Generate a dataset-specific archetype variance sweep."
    )

    # Prevent unverified real-data execution.

    if args.dataset != "synthetic":
        raise ValueError(
            "Real-data archetype analysis requires "
            "verified model artifacts and evaluation splits."
        )

    run_dir = paths["model_dir"]
    sweep_dir = paths["sweep_dir"]

    k_values = load_sweep_settings(config)

    print_heading(
        "ARCHETYPE VARIANCE SWEEP"
    )

    print("Dataset:", paths["dataset"])
    print("Run prefix:", paths["run_prefix"])
    print("Model directory:", run_dir)
    print("Sweep directory:", sweep_dir)

    # Record original artifact hashes.

    original_hashes = snapshot_original_artifacts(
        run_dir
    )

    original_k, original_variance = (
        load_original_variance(run_dir)
    )

    n_users, n_dimensions = (
        load_embedding_dimensions(run_dir)
    )

    if max(k_values) > n_users:
        raise ValueError(
            "Archetype count exceeds the number of players."
        )

    print("\nPlayers:", n_users)
    print("Embedding dimensions:", n_dimensions)
    print("Original archetype count:", original_k)

    print(
        "Original explained variance:",
        f"{original_variance:.8f}",
    )

    print("Sweep configurations:", k_values)
    print("Replace original archetypes: False")
    print("Retrain LightGCN: False")

    # Refit archetypes using the saved player embeddings.

    try:

        results = refit_archetypes(
            run_dir=run_dir,
            ks=k_values,
            overrides=None,
            save=False,
            verbose=True,
        )

    finally:

        # Verify that the original model files remain unchanged.

        print_heading(
            "ORIGINAL ARTIFACT VERIFICATION"
        )

        verify_original_artifacts(
            run_dir,
            original_hashes,
        )

    # Validate the generated sweep artifacts.

    print_heading(
        "SWEEP RESULT VALIDATION"
    )

    results = validate_sweep_results(
        results,
        sweep_dir,
        k_values,
        n_users,
        n_dimensions,
    )

    verify_reference_variance(
        results,
        original_k,
        original_variance,
    )

    print_sweep_results(results)

    print("\nDataset:", paths["dataset"])
    print("Sweep directory:", sweep_dir)
    print("Verified sweep configurations:", len(results))

    print_heading(
        "ARCHETYPE VARIANCE SWEEP COMPLETE"
    )

# ============================================================
# EXECUTE THE SCRIPT
# ============================================================
if __name__ == "__main__":
    main()