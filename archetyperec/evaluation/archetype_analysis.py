# Archetype analysis and interpretation for Part C.

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from archetyperec.evaluation.beyond_accuracy import (
    normalize_metadata_values,
    validate_catalog,
)

# ============================================================
# ARCHETYPE VALIDATION
# ============================================================
def validate_archetype_weights(weights):
    # Validate player archetype membership weights.
    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 2 or min(weights.shape) == 0:
        raise ValueError(
            "Archetype weights must be a nonempty 2D matrix"
        )

    if not np.isfinite(weights).all():
        raise ValueError("Non-finite archetype weights")

    if (weights < 0).any():
        raise ValueError("Negative archetype weights")

    if not np.allclose(
        weights.sum(axis=1),
        1.0,
        atol=1e-5,
        rtol=0,
    ):
        raise ValueError(
            "Archetype weights must sum to one"
        )

    return weights

def validate_archetype_artifacts(
    archetypes,
    weights,
    user_factors,
    item_factors,
    center,
):
    # Validate dimensions of trained archetype artifacts.
    weights = validate_archetype_weights(weights)
    archetypes = np.asarray(archetypes, dtype=float)
    user_factors = np.asarray(user_factors, dtype=float)
    item_factors = np.asarray(item_factors, dtype=float)
    center = np.asarray(center, dtype=float)

    for matrix in (
        archetypes,
        user_factors,
        item_factors,
    ):
        if matrix.ndim != 2 or min(matrix.shape) == 0:
            raise ValueError("Invalid embedding dimensions")

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite embedding values")

    if weights.shape[0] != user_factors.shape[0]:
        raise ValueError("Player counts do not match")

    if weights.shape[1] != archetypes.shape[0]:
        raise ValueError("Archetype counts do not match")

    dimension = user_factors.shape[1]

    if (
        archetypes.shape[1] != dimension
        or item_factors.shape[1] != dimension
        or center.shape != (dimension,)
    ):
        raise ValueError("Embedding dimensions do not match")

    if not np.isfinite(center).all():
        raise ValueError("Invalid archetype center")

# ============================================================
# LOAD TRAINED ARCHETYPE ARTIFACTS
# ============================================================
def load_archetype_artifacts(run_dir):
    # Load archetype matrices and trained embeddings.
    run_dir = Path(run_dir)
    with np.load(run_dir / "archetypes.npz") as data:
        archetypes = data["A"].copy()
        weights = data["S"].copy()
        center = data["center"].copy()
        variance = float(
            data["variance_explained"].item()
        )

    with np.load(run_dir / "embeddings.npz") as data:
        user_factors = data["user_factors"].copy()
        item_factors = data["item_factors"].copy()

    validate_archetype_artifacts(
        archetypes,
        weights,
        user_factors,
        item_factors,
        center,
    )

    if not np.isfinite(variance):
        raise ValueError("Invalid explained variance")

    return {
        "archetypes": archetypes,
        "weights": weights,
        "center": center,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "variance_explained": variance,
    }

# ============================================================
# PLAYER ARCHETYPE DISTRIBUTIONS
# ============================================================
def summarize_archetype_weights(weights):
    # Summarize membership and dominant archetypes.
    weights = validate_archetype_weights(weights)
    dominant = np.argmax(weights, axis=1)
    rows = []
    for index in range(weights.shape[1]):
        values = weights[:, index]
        count = int(
            np.sum(dominant == index)
        )

        rows.append({
            "archetype": f"Archetype {index + 1}",
            "mean_weight": float(values.mean()),
            "median_weight": float(np.median(values)),
            "std_weight": float(values.std()),
            "dominant_users": count,
            "dominant_share": count / len(weights),
            "n_users": len(weights),
        })

    return pd.DataFrame(rows)

def calculate_membership_entropy(weights):
    # Measure how mixed each player's membership is."""
    weights = validate_archetype_weights(weights)
    k = weights.shape[1]

    if k == 1:
        return np.zeros(len(weights))

    safe_weights = np.where(
        weights > 0,
        weights,
        1.0,
    )

    entropy = -np.sum(
        weights * np.log(safe_weights),
        axis=1,
    )

    return np.clip(
        entropy / np.log(k),
        0.0,
        1.0,
    )

def summarize_membership_entropy(weights):
    # Summarize player archetype membership entropy."""
    values = calculate_membership_entropy(weights)
    return pd.DataFrame([{
        "mean_entropy": float(values.mean()),
        "median_entropy": float(np.median(values)),
        "std_entropy": float(values.std()),
        "minimum_entropy": float(values.min()),
        "maximum_entropy": float(values.max()),
        "n_users": len(values),
    }])

# ============================================================
# ARCHETYPE RECONSTRUCTION
# ============================================================
def reconstruct_user_embeddings(
    weights,
    archetypes,
    center,
):
    # Reconstruct embeddings from archetype memberships.
    weights = validate_archetype_weights(weights)
    archetypes = np.asarray(archetypes, dtype=float)
    center = np.asarray(center, dtype=float)

    if archetypes.ndim != 2:
        raise ValueError("Invalid archetype matrix")

    if weights.shape[1] != archetypes.shape[0]:
        raise ValueError("Archetype counts do not match")

    if center.shape != (archetypes.shape[1],):
        raise ValueError("Invalid center dimensions")

    if (
        not np.isfinite(archetypes).all()
        or not np.isfinite(center).all()
    ):
        raise ValueError("Invalid reconstruction values")

    return weights @ archetypes + center

def calculate_reconstruction_errors(
    user_factors,
    weights,
    archetypes,
    center,
):
    # Calculate per-player reconstruction errors.
    original = np.asarray(user_factors, dtype=float)
    reconstructed = reconstruct_user_embeddings(
        weights,
        archetypes,
        center,
    )

    if original.shape != reconstructed.shape:
        raise ValueError("Reconstruction dimensions differ")

    if not np.isfinite(original).all():
        raise ValueError("Invalid user embeddings")

    return np.linalg.norm(
        original - reconstructed,
        axis=1,
    )

# ============================================================
# VARIANCE EXPLAINED
# ============================================================
def calculate_explained_variance(
    user_factors,
    reconstructed,
):
    # Calculate explained variance using reconstruction SSE.
    original = np.asarray(user_factors, dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)
    if (
        original.ndim != 2
        or min(original.shape) == 0
        or original.shape != reconstructed.shape
    ):
        raise ValueError("Invalid reconstruction dimensions")

    if (
        not np.isfinite(original).all()
        or not np.isfinite(reconstructed).all()
    ):
        raise ValueError("Invalid reconstruction values")

    residual = np.sum(
        (original - reconstructed) ** 2
    )

    total = np.sum(
        (original - original.mean(axis=0)) ** 2
    )

    if total == 0:
        raise ValueError("User embeddings have zero variance")

    return float(1.0 - residual / total)

def summarize_variance_results(results):
    # Validate and organize variance results across K.
    frame = pd.DataFrame(results).copy()

    required = {"k", "variance_explained"}

    if not required.issubset(frame.columns):
        raise ValueError("Missing variance result columns")

    if frame.empty:
        raise ValueError("Variance results cannot be empty")

    frame["k"] = pd.to_numeric(
        frame["k"],
        errors="raise",
    )

    frame["variance_explained"] = pd.to_numeric(
        frame["variance_explained"],
        errors="raise",
    )

    if (
        not np.isfinite(frame["k"]).all()
        or (frame["k"] <= 0).any()
        or (frame["k"] % 1 != 0).any()
    ):
        raise ValueError("Invalid archetype counts")

    if frame["k"].duplicated().any():
        raise ValueError("Duplicate archetype counts")

    if not np.isfinite(
        frame["variance_explained"]
    ).all():
        raise ValueError("Invalid explained variance")

    if (frame["variance_explained"] > 1).any():
        raise ValueError("Explained variance exceeds one")

    frame["k"] = frame["k"].astype(int)

    return frame.sort_values("k").reset_index(drop=True)

# ============================================================
# ARCHETYPE GAME PROFILES
# ============================================================
def calculate_archetype_item_scores(
    archetypes,
    item_factors,
):
    # Calculate game affinity for each archetype.
    archetypes = np.asarray(archetypes, dtype=float)
    item_factors = np.asarray(item_factors, dtype=float)
    if (
        archetypes.ndim != 2
        or item_factors.ndim != 2
        or min(archetypes.shape) == 0
        or min(item_factors.shape) == 0
        or archetypes.shape[1] != item_factors.shape[1]
    ):
        raise ValueError("Invalid item scoring dimensions")

    if (
        not np.isfinite(archetypes).all()
        or not np.isfinite(item_factors).all()
    ):
        raise ValueError("Invalid item scoring values")

    return archetypes @ item_factors.T

def identify_top_archetype_items(
    archetypes,
    item_factors,
    item_ids,
    top_n=20,
):
    # Identify games with the highest archetype affinity.
    item_ids = validate_catalog(item_ids)
    scores = calculate_archetype_item_scores(
        archetypes,
        item_factors,
    )

    if scores.shape[1] != len(item_ids):
        raise ValueError("Game IDs and embeddings do not match")

    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("Top N must be a positive integer")

    top_n = min(top_n, len(item_ids))
    rows = []

    for index, values in enumerate(scores):
        positions = np.argsort(
            -values,
            kind="stable",
        )[:top_n]

        for rank, position in enumerate(positions, start=1):
            rows.append({
                "archetype": f"Archetype {index + 1}",
                "item_id": item_ids[position],
                "rank": rank,
                "affinity_score": float(values[position]),
            })

    return pd.DataFrame(rows)

# ============================================================
# TAG-LIFT ANALYSIS
# ============================================================
def calculate_tag_lift(
    top_items,
    items,
    feature_column="tags",
):
    # Compare archetype game tags with catalog tag frequencies.
    required = {"archetype", "item_id"}

    if not required.issubset(top_items.columns):
        raise ValueError("Missing top item columns")

    if top_items.empty:
        raise ValueError("Top items cannot be empty")

    if top_items[list(required)].isna().any().any():
        raise ValueError("Missing archetype or item IDs")

    if not {"item_id", feature_column}.issubset(
        items.columns
    ):
        raise ValueError("Missing game metadata columns")

    validate_catalog(items["item_id"])

    if not set(top_items["item_id"]).issubset(
        set(items["item_id"])
    ):
        raise ValueError("Unknown archetype games")

    metadata = {}

    for _, row in items.iterrows():
        metadata[row["item_id"]] = {
            value.casefold()
            for value in normalize_metadata_values(
                row[feature_column]
            )
        }

    tags = sorted({
        tag
        for values in metadata.values()
        for tag in values
    })

    if not tags:
        raise ValueError("No available metadata tags")

    catalog_size = len(metadata)
    catalog_counts = {
        tag: sum(
            tag in values
            for values in metadata.values()
        )
        for tag in tags
    }

    rows = []
    for archetype, group in top_items.groupby(
        "archetype",
        sort=False,
    ):
        selected_ids = group["item_id"].unique()

        for tag in tags:
            count = sum(
                tag in metadata[item_id]
                for item_id in selected_ids
            )

            archetype_share = count / len(selected_ids)
            catalog_share = (
                catalog_counts[tag] / catalog_size
            )

            rows.append({
                "archetype": archetype,
                "tag": tag,
                "archetype_count": count,
                "archetype_share": archetype_share,
                "catalog_share": catalog_share,
                "lift": archetype_share / catalog_share,
            })

    return pd.DataFrame(rows)

def summarize_archetype_tags(
    tag_lift,
    top_n=5,
):
    # Identify the most distinctive tags per archetype.
    required = {
        "archetype",
        "tag",
        "lift",
        "archetype_count",
    }

    if not required.issubset(tag_lift.columns):
        raise ValueError("Missing tag-lift columns")

    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("Top N must be positive")

    selected = tag_lift.loc[
        (tag_lift["lift"] > 1)
        & (tag_lift["archetype_count"] > 0)
    ].copy()

    selected = selected.sort_values(
        ["archetype", "lift", "archetype_count", "tag"],
        ascending=[True, False, False, True],
    )

    return (
        selected.groupby("archetype", sort=False)
        .head(top_n)
        .reset_index(drop=True)
    )

# ============================================================
# ARCHETYPE RESULT EXPORTS
# ============================================================
def export_archetype_results(
    artifacts,
    item_ids,
    items,
    output_dir,
    top_n=20,
):
    # Export archetype interpretation results.
    weights = artifacts["weights"]
    archetypes = artifacts["archetypes"]
    top_items = identify_top_archetype_items(
        archetypes,
        artifacts["item_factors"],
        item_ids,
        top_n=top_n,
    )

    tag_lift = calculate_tag_lift(
        top_items,
        items,
    )

    distinctive_tags = summarize_archetype_tags(
        tag_lift,
    )

    reconstructed = reconstruct_user_embeddings(
        weights,
        archetypes,
        artifacts["center"],
    )

    errors = calculate_reconstruction_errors(
        artifacts["user_factors"],
        weights,
        archetypes,
        artifacts["center"],
    )

    calculated_variance = calculate_explained_variance(
        artifacts["user_factors"],
        reconstructed,
    )

    variance = pd.DataFrame([{
        "k": weights.shape[1],
        "variance_explained": artifacts["variance_explained"],
        "recomputed_variance": calculated_variance,
        "mean_reconstruction_error": float(errors.mean()),
    }])

    if "title" in items.columns:
        top_items = top_items.merge(
            items[["item_id", "title"]],
            on="item_id",
            how="left",
            validate="many_to_one",
        )

    outputs = {
        "archetype_distribution.csv":
            summarize_archetype_weights(weights),

        "membership_entropy.csv":
            summarize_membership_entropy(weights),

        "archetype_variance.csv":
            variance,

        "archetype_top_games.csv":
            top_items,

        "archetype_tag_lift.csv":
            tag_lift,

        "archetype_distinctive_tags.csv":
            distinctive_tags,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        paths.append(path)

    return paths