# Analyze unsuccessful game recommendations.

from pathlib import Path
import numpy as np
import pandas as pd

from archetyperec.evaluation.ranking_metrics import (
    validate_per_user_metrics,
)

from archetyperec.evaluation.beyond_accuracy import (
    validate_recommendations,
)

DEFAULT_K_VALUES = (10, 20, 50)

# ============================================================
# FAILURE IDENTIFICATION
# ============================================================
def identify_failed_recommendations(
    per_user_metrics,
    k=20,
):
    # Identify players with no relevant recommendations.
    if (
        not isinstance(k, (int, np.integer))
        or isinstance(k, (bool, np.bool_))
        or k < 1
    ):
        raise ValueError("K must be a positive integer.")

    validate_per_user_metrics(
        per_user_metrics,
        ks=(k,),
    )

    frame = per_user_metrics.copy()

    for metric in ("recall", "precision", "hit", "ndcg"):
        column = f"{metric}@{k}"
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

    hit_column = f"hit@{k}"
    if not frame[hit_column].isin([0, 1]).all():
        raise ValueError(
            "Per-user hit values must be 0 or 1."
        )

    frame["failed"] = frame[hit_column].eq(0)
    frame["outcome"] = np.where(
        frame["failed"],
        "Failure",
        "Success",
    )

    return frame

# ============================================================
# MODEL FAILURE RATES
# ============================================================
def summarize_failure_rates(
    per_user_metrics,
    ks=DEFAULT_K_VALUES,
):
    # Calculate recommendation failure rates by model.
    ks = tuple(ks)

    if not ks:
        raise ValueError("At least one K value is required.")

    if len(set(ks)) != len(ks):
        raise ValueError("K values must be unique.")

    records = []

    for k in ks:
        frame = identify_failed_recommendations(
            per_user_metrics,
            k=k,
        )

        for model, group in frame.groupby("model"):
            n_users = len(group)
            n_failures = int(group["failed"].sum())
            n_successes = n_users - n_failures
            records.append({
                "model": model,
                "k": k,
                "n_users": n_users,
                "n_failures": n_failures,
                "n_successes": n_successes,
                "failure_rate": n_failures / n_users,
                "success_rate": n_successes / n_users,
            })

    return pd.DataFrame(records)

# ============================================================
# SEGMENT VALIDATION
# ============================================================
def merge_failure_segments(
    per_user_metrics,
    segments,
    k=20,
):
    # Combine recommendation outcomes with player segments.
    if "user_id" not in segments.columns:
        raise ValueError(
            "Segments must contain user_id."
        )

    if segments["user_id"].isna().any():
        raise ValueError(
            "Segment user IDs cannot be missing."
        )

    if segments["user_id"].duplicated().any():
        raise ValueError(
            "Segment user IDs must be unique."
        )

    frame = identify_failed_recommendations(
        per_user_metrics,
        k=k,
    )

    overlapping_columns = (
        set(frame.columns)
        & set(segments.columns)
    ) - {"user_id"}

    if overlapping_columns:
        raise ValueError(
            "Overlapping metric and segment columns: "
            f"{sorted(overlapping_columns)}"
        )

    merged = frame.merge(
        segments,
        on="user_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if merged["_merge"].ne("both").any():
        raise ValueError(
            "Some players are missing segment information."
        )

    return merged.drop(columns="_merge")

# ============================================================
# SEGMENT FAILURE ANALYSIS
# ============================================================
def summarize_segment_failures(
    per_user_metrics,
    segments,
    segment_column,
    k=20,
):
    # Calculate failure rates for each player segment.
    if segment_column not in segments.columns:
        raise ValueError(
            f"Missing segment column: {segment_column}"
        )

    frame = merge_failure_segments(
        per_user_metrics,
        segments,
        k=k,
    )

    if frame[segment_column].isna().any():
        raise ValueError(
            "Segment labels cannot be missing."
        )

    records = []

    for (model, segment), group in frame.groupby(
        ["model", segment_column],
        observed=True,
    ):

        n_users = len(group)
        n_failures = int(group["failed"].sum())
        records.append({
            "model": model,
            "segment_type": segment_column,
            "segment": segment,
            "k": k,
            "n_users": n_users,
            "n_failures": n_failures,
            "n_successes": n_users - n_failures,
            "failure_rate": n_failures / n_users,
        })

    return pd.DataFrame(records)

# ============================================================
# POPULARITY-ONLY RECOMMENDATIONS
# ============================================================
def identify_popularity_only_recommendations(
    recommendations,
    item_popularity,
    k=20,
):
    # Identify recommendation lists containing only head items.
    if (
        not isinstance(k, (int, np.integer))
        or isinstance(k, (bool, np.bool_))
        or k < 1
    ):
        raise ValueError(
            "K must be a positive integer."
        )

    validate_recommendations(
        recommendations
    )

    frame = recommendations.copy()
    frame["rank"] = pd.to_numeric(
        frame["rank"],
        errors="raise",
    ).astype(int)

    required = {
        "item_id",
        "is_long_tail",
    }

    if not required.issubset(item_popularity.columns):
        raise ValueError(
            "Popularity data must contain item_id "
            "and is_long_tail."
        )

    popularity = item_popularity[
        ["item_id", "is_long_tail"]
    ].copy()

    if popularity.empty:
        raise ValueError(
            "Popularity data cannot be empty."
        )

    if popularity["item_id"].isna().any():
        raise ValueError(
            "Popularity item IDs cannot be missing."
        )

    if popularity["item_id"].duplicated().any():
        raise ValueError(
            "Popularity item IDs must be unique."
        )

    if not popularity["is_long_tail"].isin(
        [True, False]
    ).all():
        raise ValueError(
            "Invalid long-tail labels."
        )

    popularity["is_long_tail"] = (
        popularity["is_long_tail"].astype(bool)
    )

    frame = frame.loc[
        frame["rank"] <= k
    ].copy()

    frame = frame.merge(
        popularity,
        on="item_id",
        how="left",
        validate="many_to_one",
    )

    if frame["is_long_tail"].isna().any():
        raise ValueError(
            "Some recommended games lack popularity data."
        )

    records = []

    for (model, user_id), group in frame.groupby(
        ["model", "user_id"]
    ):

        if len(group) != k:
            raise ValueError(
                "Each recommendation list must contain "
                f"at least {k} games."
            )

        tail_count = int(
            group["is_long_tail"].sum()
        )

        popular_count = len(group) - tail_count
        records.append({
            "model": model,
            "user_id": user_id,
            "k": k,
            "n_recommendations": len(group),
            "n_long_tail": tail_count,
            "n_popular": popular_count,
            "popular_only": tail_count == 0,
            "popular_share": popular_count / len(group),
        })

    return pd.DataFrame(records)

# ============================================================
# LIGHT PLAYER FAILURE ANALYSIS
# ============================================================
def analyze_light_player_failures(
    per_user_metrics,
    recommendations,
    segments,
    item_popularity,
    k=20,
):
    # Analyze popularity-only recommendations for light players.
    frame = merge_failure_segments(
        per_user_metrics,
        segments,
        k=k,
    )

    if "activity_segment" not in frame.columns:
        raise ValueError(
            "Missing activity_segment column."
        )

    if frame["activity_segment"].isna().any():
        raise ValueError(
            "Activity segment labels cannot be missing."
        )

    popularity = identify_popularity_only_recommendations(
        recommendations,
        item_popularity,
        k=k,
    )

    frame = frame.merge(
        popularity.drop(columns="k"),
        on=["model", "user_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if frame["_merge"].ne("both").any():
        raise ValueError(
            "Some evaluated players lack recommendations."
        )

    frame = frame.drop(columns="_merge")
    light = frame.loc[
        frame["activity_segment"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("light")
    ].copy()

    columns = [
        "model",
        "k",
        "n_light_players",
        "n_failed",
        "n_popular_only",
        "n_failed_popular_only",
        "failure_rate",
        "popular_only_rate",
        "failed_popular_only_rate",
        "mean_popular_share",
    ]

    records = []

    for model, group in light.groupby("model"):
        n_users = len(group)
        popular_only = group["popular_only"].astype(bool)
        failed = group["failed"].astype(bool)
        both = popular_only & failed
        records.append({
            "model": model,
            "k": k,
            "n_light_players": n_users,
            "n_failed": int(failed.sum()),
            "n_popular_only": int(popular_only.sum()),
            "n_failed_popular_only": int(both.sum()),
            "failure_rate": float(failed.mean()),
            "popular_only_rate": float(
                popular_only.mean()
            ),
            "failed_popular_only_rate": float(
                both.mean()
            ),
            "mean_popular_share": float(
                group["popular_share"].mean()
            ),
        })

    return pd.DataFrame(
        records,
        columns=columns,
    )

# ============================================================
# SUCCESS VS FAILURE
# ============================================================
def compare_successful_and_failed_players(
    per_user_metrics,
    segments,
    k=20,
):
    # Compare training activity and ranking performance.
    frame = merge_failure_segments(
        per_user_metrics,
        segments,
        k=k,
    )

    metrics = [
        f"recall@{k}",
        f"precision@{k}",
        f"ndcg@{k}",
    ]

    optional_columns = [
        "interaction_count",
        "n_train_items",
        "n_interactions",
        "mean_item_popularity",
        "dominant_weight",
    ]

    metrics.extend(
        column
        for column in optional_columns
        if column in frame.columns
    )

    for metric in metrics:
        frame[metric] = pd.to_numeric(
            frame[metric],
            errors="raise",
        )

        if not np.isfinite(frame[metric]).all():
            raise ValueError(
                f"Invalid values in {metric}."
            )

    records = []

    for (model, outcome), group in frame.groupby(
        ["model", "outcome"]
    ):

        record = {
            "model": model,
            "outcome": outcome,
            "k": k,
            "n_users": len(group),
        }

        for metric in metrics:
            record[f"mean_{metric}"] = float(
                group[metric].mean()
            )

        records.append(record)

    return pd.DataFrame(records)

# ============================================================
# FAILURE CASE SELECTION
# ============================================================
def select_failure_cases(
    per_user_metrics,
    segments,
    k=20,
    max_cases=10,
):
    # Select a reproducible set of unsuccessful players.
    if (
        not isinstance(max_cases, (int, np.integer))
        or isinstance(max_cases, (bool, np.bool_))
        or max_cases < 1
    ):
        raise ValueError(
            "max_cases must be a positive integer."
        )

    frame = merge_failure_segments(
        per_user_metrics,
        segments,
        k=k,
    )

    failed = frame.loc[
        frame["failed"]
    ].copy()

    failed["_sort_id"] = (
        failed["user_id"].astype(str)
    )

    failed = failed.sort_values(
        ["model", "_sort_id"]
    )

    selected = (
        failed.groupby("model")
        .head(max_cases)
        .drop(columns="_sort_id")
        .reset_index(drop=True)
    )

    return selected

# ============================================================
# EXPORT RESULTS
# ============================================================
def export_failure_results(
    per_user_metrics,
    segments,
    output_dir,
    recommendations=None,
    item_popularity=None,
    ks=DEFAULT_K_VALUES,
    primary_k=20,
):
    # Generate and export aggregate failure analysis tables.
    ks = tuple(ks)
    if primary_k not in ks:
        raise ValueError(
            "Primary K must be included in K values."
        )

    if (
        recommendations is None
    ) != (
        item_popularity is None
    ):
        raise ValueError(
            "Recommendations and popularity data "
            "must be supplied together."
        )

    tables = {
        "failure_rates.csv": summarize_failure_rates(
            per_user_metrics,
            ks=ks,
        ),

        "success_vs_failure.csv":
            compare_successful_and_failed_players(
                per_user_metrics,
                segments,
                k=primary_k,
            ),
    }

    segment_columns = {
        "activity_segment": "activity_failure_rates.csv",
        "popularity_segment": "popularity_failure_rates.csv",
        "dominant_archetype": "archetype_failure_rates.csv",
    }

    for column, filename in segment_columns.items():
        if column in segments.columns:
            tables[filename] = summarize_segment_failures(
                per_user_metrics,
                segments,
                segment_column=column,
                k=primary_k,
            )

    if recommendations is not None:
        tables["light_player_failures.csv"] = (
            analyze_light_player_failures(
                per_user_metrics,
                recommendations,
                segments,
                item_popularity,
                k=primary_k,
            )
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    for filename, table in tables.items():
        path = output_dir / filename
        table.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    return paths