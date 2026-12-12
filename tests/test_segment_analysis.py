# Automated tests for Part C player segment analysis.

import numpy as np
import pandas as pd
import pytest
from archetyperec.evaluation.segment_analysis import (
    validate_interactions,
    calculate_user_activity,
    assign_activity_segments,
    calculate_item_popularity,
    calculate_user_popularity_preference,
    assign_popularity_segments,
    assign_dominant_archetypes,
    build_user_segments,
    summarize_segment_performance,
    summarize_user_metric_distributions,
    export_segment_results,
)

from archetyperec.visualization.segment_plots import (
    generate_segment_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def interactions():
    rows = []

    for index in range(12):
        for item in range(index + 1):
            rows.append({
                "user_id": f"user_{index}",
                "item_id": f"game_{item}",
            })

    return pd.DataFrame(rows)

@pytest.fixture
def per_user_metrics():
    models = {
        "popularity": 0.10,
        "itemknn": 0.20,
        "svd": 0.15,
        "lightgcn": 0.30,
    }

    rows = []
    for model, base_score in models.items():
        for index in range(12):
            score = base_score + index * 0.01

            row = {
                "user_id": f"user_{index}",
                "model": model,
            }

            for k in (10, 20, 50):
                row[f"recall@{k}"] = score
                row[f"precision@{k}"] = score / 2
                row[f"hit@{k}"] = float(index % 2 == 0)
                row[f"ndcg@{k}"] = score

            rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# INTERACTION VALIDATION TESTS
# ============================================================
def test_validate_interactions(interactions):
    validate_interactions(interactions)

def test_missing_interaction_columns(interactions):
    frame = interactions.drop(columns=["item_id"])

    with pytest.raises(
        ValueError,
        match="Missing interaction columns",
    ):
        validate_interactions(frame)

def test_empty_interactions(interactions):
    with pytest.raises(
        ValueError,
        match="Interactions cannot be empty",
    ):
        validate_interactions(interactions.iloc[:0])

# ============================================================
# PLAYER ACTIVITY TESTS
# ============================================================
def test_calculate_user_activity(interactions):
    result = calculate_user_activity(interactions)
    assert len(result) == 12
    assert result["interaction_count"].min() == 1
    assert result["interaction_count"].max() == 12

def test_duplicate_interactions_not_counted(interactions):
    frame = pd.concat(
        [interactions, interactions],
        ignore_index=True,
    )

    result = calculate_user_activity(frame)
    assert result["interaction_count"].max() == 12

def test_assign_activity_segments(interactions):
    result = assign_activity_segments(
        calculate_user_activity(interactions)
    )

    assert set(result["activity_segment"]) == {
        "light",
        "moderate",
        "heavy",
    }

def test_equal_activity_segments():
    frame = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "interaction_count": [5, 5, 5],
    })

    result = assign_activity_segments(frame)
    assert (result["activity_segment"] == "moderate").all()

def test_invalid_activity_quantiles(interactions):
    with pytest.raises(
        ValueError,
        match="Invalid segmentation quantiles",
    ):
        assign_activity_segments(
            calculate_user_activity(interactions),
            light_max_quantile=0.8,
            heavy_min_quantile=0.2,
        )

# ============================================================
# POPULARITY SEGMENT TESTS
# ============================================================
def test_calculate_item_popularity(interactions):
    result = calculate_item_popularity(interactions)
    assert len(result) == 12
    assert result["item_popularity"].max() == 12

def test_user_popularity_preference(interactions):
    result = calculate_user_popularity_preference(
        interactions
    )

    assert len(result) == 12
    assert (
        result["mean_item_popularity"] > 0
    ).all()

def test_assign_popularity_segments(interactions):
    preferences = calculate_user_popularity_preference(
        interactions
    )

    result = assign_popularity_segments(
        preferences
    )

    assert set(result["popularity_segment"]) == {
        "niche",
        "mixed",
        "mainstream",
    }

def test_equal_popularity_segments():
    frame = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "mean_item_popularity": [5.0, 5.0, 5.0],
    })

    result = assign_popularity_segments(frame)
    assert (result["popularity_segment"] == "mixed").all()

# ============================================================
# ARCHETYPE SEGMENT TESTS
# ============================================================
def test_assign_dominant_archetypes():
    weights = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
    ])

    result = assign_dominant_archetypes(
        ["u1", "u2", "u3"],
        weights,
    )

    assert result["dominant_archetype"].tolist() == [
        "Archetype 1",
        "Archetype 2",
        "Archetype 3",
    ]

def test_invalid_archetype_weights():
    with pytest.raises(
        ValueError,
        match="must sum to one",
    ):
        assign_dominant_archetypes(
            ["u1"],
            [[0.5, 0.2]],
        )

def test_mismatched_archetype_users():
    with pytest.raises(
        ValueError,
        match="counts do not match",
    ):
        assign_dominant_archetypes(
            ["u1", "u2"],
            [[0.5, 0.5]],
        )

# ============================================================
# COMBINED SEGMENT TESTS
# ============================================================
def test_build_user_segments(interactions):
    result = build_user_segments(interactions)

    assert len(result) == 12
    assert result["user_id"].is_unique
    assert {
        "activity_segment",
        "popularity_segment",
        "interaction_count",
        "mean_item_popularity",
    }.issubset(result.columns)

def test_summarize_segment_performance(
    interactions,
    per_user_metrics,
):
    segments = build_user_segments(interactions)
    result = summarize_segment_performance(
        per_user_metrics,
        segments,
        "activity_segment",
    )

    assert len(result) == 12
    assert result["ndcg@20"].between(0, 1).all()
    counts = result.groupby("model")["n_users"].sum()
    assert (counts == 12).all()

def test_missing_evaluation_segments(
    interactions,
    per_user_metrics,
):
    segments = build_user_segments(interactions)
    segments = segments.iloc[1:]

    with pytest.raises(
        ValueError,
        match="missing segments",
    ):
        summarize_segment_performance(
            per_user_metrics,
            segments,
            "activity_segment",
        )

def test_user_metric_distributions(per_user_metrics):
    result = summarize_user_metric_distributions(
        per_user_metrics
    )

    assert len(result) == 48
    assert (result["n_users"] == 12).all()
    assert result["zero_score_share"].between(0, 1).all()

# ============================================================
# RESULT EXPORT TESTS
# ============================================================
def test_export_segment_results(
    interactions,
    per_user_metrics,
    tmp_path,
):
    segments = build_user_segments(interactions)
    paths = export_segment_results(
        per_user_metrics,
        segments,
        tmp_path,
    )

    assert len(paths) == 4
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0

# ============================================================
# SEGMENT VISUALIZATION TESTS
# ============================================================
def test_generate_segment_plots(
    interactions,
    per_user_metrics,
    tmp_path,
):
    segments = build_user_segments(interactions)
    paths = generate_segment_plots(
        per_user_metrics,
        segments,
        tmp_path,
        dpi=80,
    )

    assert len(paths) == 5
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0
        with path.open("rb") as file:
            assert file.read(8) == b"\x89PNG\r\n\x1a\n"

def test_generate_archetype_segment_plots(
    interactions,
    per_user_metrics,
    tmp_path,
):
    segments = build_user_segments(interactions)
    weights = np.array([
        [0.8, 0.2] if index % 2 == 0
        else [0.2, 0.8]
        for index in range(len(segments))
    ])

    archetypes = assign_dominant_archetypes(
        segments["user_id"],
        weights,
    )

    segments = segments.merge(
        archetypes,
        on="user_id",
        validate="one_to_one",
    )

    paths = generate_segment_plots(
        per_user_metrics,
        segments,
        tmp_path,
        dpi=80,
    )

    assert len(paths) == 7
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0