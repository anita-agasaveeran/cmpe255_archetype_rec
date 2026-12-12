# Beyond-accuracy evaluation metrics for Part C.

from __future__ import annotations
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from archetyperec.evaluation.segment_analysis import (
    validate_interactions,
)

# ============================================================
# RECOMMENDATION VALIDATION
# ============================================================
def validate_recommendations(
    recommendations: pd.DataFrame,
) -> None:
    # Validate ranked recommendation data.
    required = {
        "user_id",
        "model",
        "item_id",
        "rank",
    }

    missing = required - set(recommendations.columns)

    if missing:
        raise ValueError(
            f"Missing recommendation columns: {sorted(missing)}"
        )

    if recommendations.empty:
        raise ValueError("Recommendations cannot be empty")

    if recommendations[list(required)].isna().any().any():
        raise ValueError("Missing recommendation values")

    ranks = pd.to_numeric(
        recommendations["rank"],
        errors="raise",
    )

    if not np.isfinite(ranks).all():
        raise ValueError("Invalid recommendation ranks")

    if (ranks < 1).any() or (ranks % 1 != 0).any():
        raise ValueError("Ranks must be positive integers")

    if recommendations.duplicated(
        ["model", "user_id", "item_id"]
    ).any():
        raise ValueError("Duplicate recommended items")

    normalized = recommendations.assign(rank=ranks)

    if normalized.duplicated(
        ["model", "user_id", "rank"]
    ).any():
        raise ValueError("Duplicate recommendation ranks")

    for _, group in normalized.groupby(
        ["model", "user_id"],
        sort=False,
    ):
        actual = sorted(group["rank"].tolist())
        expected = list(range(1, len(group) + 1))

        if actual != expected:
            raise ValueError(
                "Recommendation ranks must be consecutive"
            )

def validate_catalog(
    catalog_item_ids,
) -> list:
    # Validate the complete game catalog.
    catalog = list(catalog_item_ids)

    if not catalog:
        raise ValueError("Catalog cannot be empty")

    series = pd.Series(catalog)

    if series.isna().any():
        raise ValueError("Missing catalog item IDs")

    if series.duplicated().any():
        raise ValueError("Duplicate catalog item IDs")

    return catalog

def validate_recommendation_catalog(
    recommendations: pd.DataFrame,
    catalog_item_ids,
) -> list:
    # Ensure recommended games belong to the catalog.
    validate_recommendations(recommendations)

    catalog = validate_catalog(catalog_item_ids)

    unknown = (
        set(recommendations["item_id"])
        - set(catalog)
    )

    if unknown:
        raise ValueError(
            "Recommendations contain unknown catalog items"
        )

    return catalog

def select_top_k(
    recommendations: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    # Select the first K recommendations per player.
    validate_recommendations(recommendations)

    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("K must be a positive integer")

    frame = recommendations.copy()
    frame["rank"] = pd.to_numeric(
        frame["rank"],
        errors="raise",
    ).astype(int)

    return (
        frame.loc[frame["rank"] <= k]
        .sort_values(["model", "user_id", "rank"])
        .reset_index(drop=True)
    )

# ============================================================
# TRAINING ITEM POPULARITY
# ============================================================
def calculate_training_popularity(
    interactions: pd.DataFrame,
    catalog_item_ids,
) -> pd.DataFrame:
    # Calculate game popularity using training data only.
    validate_interactions(interactions)

    catalog = validate_catalog(catalog_item_ids)
    frame = interactions.copy()

    if "split" in frame.columns:
        frame = frame.loc[
            frame["split"] == "train"
        ].copy()

    validate_interactions(frame)
    unknown = set(frame["item_id"]) - set(catalog)

    if unknown:
        raise ValueError(
            "Training data contains unknown catalog items"
        )

    unique_interactions = frame[
        ["user_id", "item_id"]
    ].drop_duplicates()

    counts = (
        unique_interactions.groupby("item_id")["user_id"]
        .nunique()
        .rename("training_popularity")
    )

    result = pd.DataFrame({
        "item_id": catalog,
    })

    result["training_popularity"] = (
        result["item_id"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

    total = result["training_popularity"].sum()

    # Laplace smoothing prevents zero probabilities.
    result["popularity_probability"] = (
        result["training_popularity"] + 1
    ) / (total + len(result))

    return result

def assign_long_tail_items(
    popularity: pd.DataFrame,
    long_tail_quantile: float = 0.80,
) -> pd.DataFrame:
    # Identify games outside the most popular catalog group.
    required = {
        "item_id",
        "training_popularity",
    }

    if not required.issubset(popularity.columns):
        raise ValueError("Missing popularity columns")

    if popularity.empty:
        raise ValueError("Popularity data cannot be empty")

    if not 0 < long_tail_quantile < 1:
        raise ValueError("Invalid long-tail quantile")

    result = popularity.copy()
    if result["item_id"].isna().any():
        raise ValueError("Missing item IDs")

    if result["item_id"].duplicated().any():
        raise ValueError("Duplicate item IDs")

    counts = pd.to_numeric(
        result["training_popularity"],
        errors="raise",
    )

    if not np.isfinite(counts).all():
        raise ValueError("Invalid popularity values")

    if (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Invalid popularity values")

    result["training_popularity"] = counts

    # Sort deterministically to resolve popularity ties.
    result["_item_sort"] = (
        result["item_id"].astype(str)
    )

    result = result.sort_values(
        ["training_popularity", "_item_sort"],
        ascending=[False, True],
    ).reset_index(drop=True)

    head_count = max(
        1,
        int(np.ceil(
            len(result) * (1 - long_tail_quantile)
            - 1e-12
        )),
    )

    result["popularity_rank"] = np.arange(
        1,
        len(result) + 1,
    )

    result["is_long_tail"] = (
        result["popularity_rank"] > head_count
    )

    return result.drop(columns="_item_sort")

# ============================================================
# CATALOG COVERAGE
# ============================================================
def calculate_catalog_coverage(
    recommendations: pd.DataFrame,
    catalog_item_ids,
) -> float:
    # Measure the fraction of games recommended.
    catalog = validate_recommendation_catalog(
        recommendations,
        catalog_item_ids,
    )

    return float(
        recommendations["item_id"].nunique()
        / len(catalog)
    )

# ============================================================
# POPULARITY BIAS AND LONG-TAIL SHARE
# ============================================================
def merge_recommendation_popularity(
    recommendations: pd.DataFrame,
    popularity: pd.DataFrame,
) -> pd.DataFrame:
    # Attach training popularity to recommendations.
    validate_recommendations(recommendations)

    if "item_id" not in popularity.columns:
        raise ValueError("Missing popularity item IDs")

    if popularity["item_id"].duplicated().any():
        raise ValueError("Duplicate popularity item IDs")

    merged = recommendations.merge(
        popularity,
        on="item_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if (merged["_merge"] != "both").any():
        raise ValueError(
            "Missing popularity for recommended games"
        )

    return merged.drop(columns="_merge")

def calculate_popularity_bias(
    recommendations: pd.DataFrame,
    popularity: pd.DataFrame,
) -> float:
    # Calculate average training popularity of recommendations.
    merged = merge_recommendation_popularity(
        recommendations,
        popularity,
    )

    values = pd.to_numeric(
        merged["training_popularity"],
        errors="raise",
    )

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid popularity values")

    return float(values.mean())

def calculate_long_tail_share(
    recommendations: pd.DataFrame,
    popularity: pd.DataFrame,
) -> float:
    # Calculate the share of recommendations in the long tail.
    merged = merge_recommendation_popularity(
        recommendations,
        popularity,
    )

    if "is_long_tail" not in merged.columns:
        raise ValueError("Missing long-tail assignments")

    if not merged["is_long_tail"].isin(
        [True, False]
    ).all():
        raise ValueError("Invalid long-tail assignments")

    return float(
        merged["is_long_tail"].mean()
    )

# ============================================================
# NOVELTY
# ============================================================
def calculate_novelty(
    recommendations: pd.DataFrame,
    popularity: pd.DataFrame,
) -> float:
    """Calculate average recommendation self-information."""
    merged = merge_recommendation_popularity(
        recommendations,
        popularity,
    )

    probabilities = pd.to_numeric(
        merged["popularity_probability"],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid popularity probabilities")

    if (
        (probabilities <= 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Popularity probabilities must be in (0, 1]"
        )

    return float(
        (-np.log2(probabilities)).mean()
    )

# ============================================================
# GAME METADATA FEATURES
# ============================================================
def normalize_metadata_values(
    value,
) -> list[str]:
    # Normalize game genres and tags into strings.
    if value is None:
        return []

    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    if isinstance(
        value,
        (list, tuple, set, np.ndarray),
    ):
        return [
            str(item).strip()
            for item in value
            if item is not None
            and not pd.isna(item)
            and str(item).strip()
        ]

    if pd.isna(value):
        return []

    return [str(value).strip()]

def build_item_feature_matrix(
    items: pd.DataFrame,
    feature_columns=("genres", "tags"),
):
    # Create shared binary genre and tag features.
    required = {
        "item_id",
        *feature_columns,
    }

    missing = required - set(items.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    validate_catalog(items["item_id"])

    records = []
    for _, row in items.iterrows():
        features = {}
        for column in feature_columns:
            values = normalize_metadata_values(
                row[column]
            )

            for value in values:
                feature = (
                    f"{column}:{value.casefold()}"
                )

                features[feature] = 1.0
        records.append(features)

    vectorizer = DictVectorizer(
        sparse=True,
        sort=True,
    )

    matrix = vectorizer.fit_transform(records)

    if matrix.shape[1] == 0:
        raise ValueError(
            "No usable game metadata features"
        )

    return (
        matrix,
        items["item_id"].tolist(),
        vectorizer.get_feature_names_out(),
    )

# ============================================================
# INTRA-LIST DIVERSITY
# ============================================================
def calculate_diversity(
    recommendations: pd.DataFrame,
    item_features,
    feature_item_ids,
) -> float:
    # Calculate mean pairwise cosine distance within lists.
    validate_recommendations(recommendations)
    from scipy.sparse import csr_matrix
    feature_ids = validate_catalog(feature_item_ids)
    matrix = csr_matrix(
        item_features,
        dtype=float,
    )

    if matrix.shape[0] != len(feature_ids):
        raise ValueError(
            "Feature matrix and item IDs do not match"
        )

    if not np.isfinite(matrix.data).all():
        raise ValueError("Invalid item feature values")

    if (matrix.data < 0).any():
        raise ValueError(
            "Metadata features must be nonnegative"
        )

    index = {
        item_id: position
        for position, item_id in enumerate(feature_ids)
    }

    if not set(recommendations["item_id"]).issubset(index):
        raise ValueError(
            "Missing features for recommended games"
        )

    from sklearn.preprocessing import normalize

    normalized = normalize(
        matrix,
        norm="l2",
        axis=1,
    )

    nonzero_rows = (
        np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    )

    user_scores = []

    for _, group in recommendations.groupby(
        ["model", "user_id"],
        sort=False,
    ):
        positions = [
            index[item_id]
            for item_id in group["item_id"]
        ]

        positions = [
            position
            for position in positions
            if nonzero_rows[position]
        ]

        if len(positions) < 2:
            continue

        selected = normalized[positions]
        similarities = (
            selected @ selected.T
        ).toarray()

        similarities = np.clip(
            similarities,
            0.0,
            1.0,
        )

        upper = np.triu_indices(
            len(positions),
            k=1,
        )

        distances = 1.0 - similarities[upper]
        user_scores.append(
            float(distances.mean())
        )

    if not user_scores:
        return float("nan")

    return float(np.mean(user_scores))

# ============================================================
# PERSONALIZATION
# ============================================================
def calculate_personalization(
    recommendations: pd.DataFrame,
    sample_size: int = 1000,
    random_seed: int = 42,
) -> float:
    # Measure dissimilarity between player recommendation lists.
    validate_recommendations(recommendations)

    if sample_size < 2:
        raise ValueError(
            "Personalization sample size must be at least two"
        )

    if recommendations["model"].nunique() != 1:
        raise ValueError(
            "Personalization requires one model at a time"
        )

    lists = [
        set(group["item_id"])
        for _, group in recommendations.groupby(
            "user_id",
            sort=True,
        )
    ]

    if len(lists) < 2:
        return float("nan")

    rng = np.random.default_rng(random_seed)
    if len(lists) > sample_size:
        indices = rng.choice(
            len(lists),
            size=sample_size,
            replace=False,
        )

        lists = [
            lists[index]
            for index in indices
        ]

    total_distance = 0.0
    pair_count = 0

    for first, second in combinations(lists, 2):
        union = first | second
        intersection = first & second

        similarity = (
            len(intersection) / len(union)
        )

        total_distance += 1.0 - similarity
        pair_count += 1

    return float(
        total_distance / pair_count
    )

# ============================================================
# RECOMMENDATION FREQUENCY
# ============================================================
def calculate_recommendation_frequency(
    recommendations: pd.DataFrame,
    popularity: pd.DataFrame,
) -> pd.DataFrame:
    # Compare recommendation frequency with training popularity.
    validate_recommendations(recommendations)

    if recommendations["model"].nunique() != 1:
        raise ValueError(
            "Frequency analysis requires one model at a time"
        )

    validate_catalog(popularity["item_id"])
    unknown = (
        set(recommendations["item_id"])
        - set(popularity["item_id"])
    )

    if unknown:
        raise ValueError(
            "Recommendations contain unknown games"
        )

    counts = Counter(
        recommendations["item_id"]
    )

    result = popularity.copy()
    result["recommendation_count"] = (
        result["item_id"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

    result["recommendation_share"] = (
        result["recommendation_count"]
        / len(recommendations)
    )

    result["model"] = (
        recommendations["model"].iloc[0]
    )

    return result

# ============================================================
# COMPLETE BEYOND-ACCURACY EVALUATION
# ============================================================
def evaluate_beyond_accuracy(
    recommendations: pd.DataFrame,
    interactions: pd.DataFrame,
    catalog_item_ids,
    ks=(10, 20, 50),
    long_tail_quantile: float = 0.80,
    personalization_sample_size: int = 1000,
    random_seed: int = 42,
    item_features=None,
    feature_item_ids=None,
) -> pd.DataFrame:
    # Evaluate beyond-accuracy metrics for each model and K.
    catalog = validate_recommendation_catalog(
        recommendations,
        catalog_item_ids,
    )

    popularity = assign_long_tail_items(
        calculate_training_popularity(
            interactions,
            catalog,
        ),
        long_tail_quantile=long_tail_quantile,
    )

    if (item_features is None) != (
        feature_item_ids is None
    ):
        raise ValueError(
            "Item features and feature IDs must be provided together"
        )

    rows = []

    for model, group in recommendations.groupby(
        "model",
        sort=False,
    ):
        for k in ks:
            selected = select_top_k(group, k)
            diversity = float("nan")

            if item_features is not None:
                diversity = calculate_diversity(
                    selected,
                    item_features,
                    feature_item_ids,
                )

            rows.append({
                "model": model,
                "k": int(k),
                "coverage": calculate_catalog_coverage(
                    selected,
                    catalog,
                ),
                "popularity_bias": calculate_popularity_bias(
                    selected,
                    popularity,
                ),
                "long_tail_share": calculate_long_tail_share(
                    selected,
                    popularity,
                ),
                "novelty": calculate_novelty(
                    selected,
                    popularity,
                ),
                "diversity": diversity,
                "personalization": calculate_personalization(
                    selected,
                    sample_size=personalization_sample_size,
                    random_seed=random_seed,
                ),
                "n_users": int(
                    selected["user_id"].nunique()
                ),
                "n_recommendations": int(len(selected)),
            })

    return pd.DataFrame(rows)

# ============================================================
# RESULT EXPORTS
# ============================================================
def export_beyond_accuracy_results(
    recommendations: pd.DataFrame,
    interactions: pd.DataFrame,
    catalog_item_ids,
    output_dir: str | Path,
    ks=(10, 20, 50),
    long_tail_quantile: float = 0.80,
    personalization_sample_size: int = 1000,
    random_seed: int = 42,
    item_features=None,
    feature_item_ids=None,
) -> list[Path]:

    # Export beyond-accuracy metrics and recommendation frequencies.
    catalog = validate_catalog(catalog_item_ids)
    ks = tuple(ks)

    if not ks:
        raise ValueError("At least one K value is required")

    summary = evaluate_beyond_accuracy(
        recommendations=recommendations,
        interactions=interactions,
        catalog_item_ids=catalog,
        ks=ks,
        long_tail_quantile=long_tail_quantile,
        personalization_sample_size=personalization_sample_size,
        random_seed=random_seed,
        item_features=item_features,
        feature_item_ids=feature_item_ids,
    )

    popularity = assign_long_tail_items(
        calculate_training_popularity(
            interactions,
            catalog,
        ),
        long_tail_quantile=long_tail_quantile,
    )

    frequencies = []
    for model, group in recommendations.groupby(
        "model",
        sort=False,
    ):
        for k in ks:
            selected = select_top_k(group, k)
            frequency = calculate_recommendation_frequency(
                selected,
                popularity,
            )

            frequency["k"] = int(k)
            frequencies.append(frequency)

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "beyond_accuracy_metrics.csv": summary,
        "training_item_popularity.csv": popularity,
        "recommendation_frequency.csv": pd.concat(
            frequencies,
            ignore_index=True,
        ),
    }

    paths = []

    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(
            path,
            index=False,
        )

        paths.append(path)

    return paths