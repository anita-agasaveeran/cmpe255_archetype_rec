# Player segment evaluation utilities for Part C.

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from archetyperec.evaluation.ranking_metrics import (
    DEFAULT_K_VALUES,
    DEFAULT_METRICS,
    metric_columns,
    validate_per_user_metrics,
)

# ============================================================
# TRAINING INTERACTION VALIDATION
# ============================================================
def validate_interactions(
    interactions: pd.DataFrame,
) -> None:
    # Validate player-game training interactions.
    required = {"user_id", "item_id"}
    missing = required - set(interactions.columns)

    if missing:
        raise ValueError(
            f"Missing interaction columns: {sorted(missing)}"
        )

    if interactions.empty:
        raise ValueError("Interactions cannot be empty")

    if interactions[list(required)].isna().any().any():
        raise ValueError("Missing user or item IDs")

def validate_quantiles(
    lower: float,
    upper: float,
) -> None:
    # Validate lower and upper segmentation thresholds.
    if not 0 < lower < upper < 1:
        raise ValueError("Invalid segmentation quantiles")

# ============================================================
# PLAYER ACTIVITY ANALYSIS
# ============================================================
def calculate_user_activity(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    # Count unique training games per player.
    validate_interactions(interactions)

    return (
        interactions.groupby("user_id")["item_id"]
        .nunique()
        .rename("interaction_count")
        .reset_index()
    )

def assign_activity_segments(
    activity: pd.DataFrame,
    light_max_quantile: float = 0.25,
    heavy_min_quantile: float = 0.75,
) -> pd.DataFrame:
    # Classify players by training interaction activity.
    validate_quantiles(
        light_max_quantile,
        heavy_min_quantile,
    )

    required = {"user_id", "interaction_count"}

    if not required.issubset(activity.columns):
        raise ValueError("Missing activity columns")

    if activity.empty:
        raise ValueError("Activity data cannot be empty")

    result = activity.copy()

    if result["user_id"].isna().any():
        raise ValueError("Missing user IDs")

    if result["user_id"].duplicated().any():
        raise ValueError("Duplicate user IDs")

    counts = pd.to_numeric(
        result["interaction_count"],
        errors="raise",
    )

    if not np.isfinite(counts).all():
        raise ValueError("Invalid interaction counts")

    if (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Invalid interaction counts")

    result["interaction_count"] = counts
    lower = counts.quantile(light_max_quantile)
    upper = counts.quantile(heavy_min_quantile)
    result["activity_segment"] = "moderate"

    if lower < upper:
        result.loc[
            counts <= lower,
            "activity_segment",
        ] = "light"

        result.loc[
            counts >= upper,
            "activity_segment",
        ] = "heavy"

    else:
        result.loc[
            counts < lower,
            "activity_segment",
        ] = "light"

        result.loc[
            counts > upper,
            "activity_segment",
        ] = "heavy"

    return result

# ============================================================
# GAME POPULARITY ANALYSIS
# ============================================================
def calculate_item_popularity(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    # Count unique training users per game.
    validate_interactions(interactions)

    return (
        interactions.groupby("item_id")["user_id"]
        .nunique()
        .rename("item_popularity")
        .reset_index()
    )

def calculate_user_popularity_preference(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    # Calculate average game popularity for each player.
    validate_interactions(interactions)

    popularity = calculate_item_popularity(interactions)

    unique_interactions = interactions[
        ["user_id", "item_id"]
    ].drop_duplicates()

    merged = unique_interactions.merge(
        popularity,
        on="item_id",
        how="left",
        validate="many_to_one",
    )

    return (
        merged.groupby("user_id")["item_popularity"]
        .mean()
        .rename("mean_item_popularity")
        .reset_index()
    )

def assign_popularity_segments(
    preferences: pd.DataFrame,
    niche_max_quantile: float = 0.25,
    mainstream_min_quantile: float = 0.75,
) -> pd.DataFrame:
    # Classify players by game popularity preference.
    validate_quantiles(
        niche_max_quantile,
        mainstream_min_quantile,
    )

    required = {"user_id", "mean_item_popularity"}

    if not required.issubset(preferences.columns):
        raise ValueError("Missing popularity preference columns")

    if preferences.empty:
        raise ValueError("Popularity preferences cannot be empty")

    result = preferences.copy()

    if result["user_id"].isna().any():
        raise ValueError("Missing user IDs")

    if result["user_id"].duplicated().any():
        raise ValueError("Duplicate user IDs")

    values = pd.to_numeric(
        result["mean_item_popularity"],
        errors="raise",
    )

    if not np.isfinite(values).all():
        raise ValueError("Invalid popularity values")

    if (values < 0).any():
        raise ValueError("Invalid popularity values")

    result["mean_item_popularity"] = values
    lower = values.quantile(niche_max_quantile)
    upper = values.quantile(mainstream_min_quantile)
    result["popularity_segment"] = "mixed"

    if lower < upper:
        result.loc[
            values <= lower,
            "popularity_segment",
        ] = "niche"

        result.loc[
            values >= upper,
            "popularity_segment",
        ] = "mainstream"

    else:
        result.loc[
            values < lower,
            "popularity_segment",
        ] = "niche"

        result.loc[
            values > upper,
            "popularity_segment",
        ] = "mainstream"

    return result

# ============================================================
# DOMINANT ARCHETYPE SEGMENTS
# ============================================================
def assign_dominant_archetypes(
    user_ids,
    weights,
) -> pd.DataFrame:
    # Identify each player's strongest archetype.
    user_ids = list(user_ids)
    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 2:
        raise ValueError(
            "Archetype weights must be two-dimensional"
        )

    if weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError("Archetype weights cannot be empty")

    if len(user_ids) != weights.shape[0]:
        raise ValueError("User and weight counts do not match")

    if pd.Series(user_ids).isna().any():
        raise ValueError("Missing user IDs")

    if pd.Series(user_ids).duplicated().any():
        raise ValueError("Duplicate user IDs")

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
        raise ValueError("Archetype weights must sum to one")

    dominant = np.argmax(weights, axis=1)

    return pd.DataFrame({
        "user_id": user_ids,
        "dominant_archetype": [
            f"Archetype {index + 1}"
            for index in dominant
        ],
        "dominant_weight": weights.max(axis=1),
    })

# ============================================================
# COMBINED PLAYER SEGMENTS
# ============================================================
def build_user_segments(
    interactions: pd.DataFrame,
    light_max_quantile: float = 0.25,
    heavy_min_quantile: float = 0.75,
    niche_max_quantile: float = 0.25,
    mainstream_min_quantile: float = 0.75,
) -> pd.DataFrame:
    # Build activity and popularity segments.
    activity = assign_activity_segments(
        calculate_user_activity(interactions),
        light_max_quantile=light_max_quantile,
        heavy_min_quantile=heavy_min_quantile,
    )

    preferences = assign_popularity_segments(
        calculate_user_popularity_preference(interactions),
        niche_max_quantile=niche_max_quantile,
        mainstream_min_quantile=mainstream_min_quantile,
    )

    return activity.merge(
        preferences,
        on="user_id",
        how="inner",
        validate="one_to_one",
    )

# ============================================================
# SEGMENT PERFORMANCE EVALUATION
# ============================================================
def summarize_segment_performance(
    per_user_metrics: pd.DataFrame,
    segments: pd.DataFrame,
    segment_column: str,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> pd.DataFrame:
    # Calculate average ranking metrics for player segments.
    validate_per_user_metrics(
        per_user_metrics,
        ks=ks,
        metrics=metrics,
    )

    required = {"user_id", segment_column}

    if not required.issubset(segments.columns):
        raise ValueError("Missing segment columns")

    if segments[list(required)].isna().any().any():
        raise ValueError("Missing segment values")

    if segments["user_id"].duplicated().any():
        raise ValueError("Duplicate segment user IDs")

    columns = metric_columns(
        ks=ks,
        metrics=metrics,
    )

    frame = per_user_metrics.copy()
    frame[columns] = frame[columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    merged = frame.merge(
        segments[["user_id", segment_column]],
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    if merged[segment_column].isna().any():
        raise ValueError(
            "Evaluation users are missing segments"
        )

    grouped = merged.groupby(
        ["model", segment_column],
        sort=False,
    )

    summary = grouped[columns].mean()
    summary["n_users"] = grouped["user_id"].nunique()

    return summary.reset_index()

# ============================================================
# PER-USER METRIC DISTRIBUTIONS
# ============================================================
def summarize_user_metric_distributions(
    per_user_metrics: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> pd.DataFrame:
    # Summarize per-user ranking metric distributions.
    validate_per_user_metrics(
        per_user_metrics,
        ks=ks,
        metrics=metrics,
    )

    columns = metric_columns(
        ks=ks,
        metrics=metrics,
    )

    rows = []

    for model, group in per_user_metrics.groupby(
        "model",
        sort=False,
    ):
        for column in columns:
            values = pd.to_numeric(
                group[column],
                errors="raise",
            )

            metric, k = column.split("@")

            rows.append({
                "model": model,
                "metric": metric,
                "k": int(k),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std(ddof=0)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "q25": float(values.quantile(0.25)),
                "q75": float(values.quantile(0.75)),
                "zero_score_share": float(
                    (values == 0).mean()
                ),
                "n_users": int(len(values)),
            })

    return pd.DataFrame(rows)

# ============================================================
# SEGMENT RESULT EXPORTS
# ============================================================
def export_segment_results(
    per_user_metrics: pd.DataFrame,
    segments: pd.DataFrame,
    output_dir: str | Path,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> list[Path]:
    """Export player segment and distribution results."""
    output_dir = Path(output_dir)

    summaries = {
        "user_segments.csv": segments,
        "user_metric_distributions.csv":
            summarize_user_metric_distributions(
                per_user_metrics,
                ks=ks,
                metrics=metrics,
            ),
    }

    segment_columns = {
        "activity_segment": "activity_performance.csv",
        "popularity_segment": "popularity_performance.csv",
        "dominant_archetype": "archetype_performance.csv",
    }

    for column, filename in segment_columns.items():
        if column in segments.columns:
            summaries[filename] = (
                summarize_segment_performance(
                    per_user_metrics=per_user_metrics,
                    segments=segments,
                    segment_column=column,
                    ks=ks,
                    metrics=metrics,
                )
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    for filename, frame in summaries.items():
        path = output_dir / filename
        frame.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    return paths