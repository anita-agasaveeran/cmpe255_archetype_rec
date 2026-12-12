# Automated tests for beyond-accuracy evaluation.

import numpy as np
import pandas as pd
import pytest
from archetyperec.evaluation.beyond_accuracy import (
    validate_recommendations,
    validate_catalog,
    validate_recommendation_catalog,
    select_top_k,
    calculate_training_popularity,
    assign_long_tail_items,
    calculate_catalog_coverage,
    calculate_popularity_bias,
    calculate_long_tail_share,
    calculate_novelty,
    build_item_feature_matrix,
    calculate_diversity,
    calculate_personalization,
    calculate_recommendation_frequency,
    evaluate_beyond_accuracy,
    export_beyond_accuracy_results,
)

from archetyperec.visualization.beyond_accuracy_plots import (
    validate_beyond_accuracy_summary,
    plot_beyond_accuracy_metric,
    plot_recommendation_frequency,
    generate_beyond_accuracy_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def catalog():
    return ["a", "b", "c", "d", "e"]

@pytest.fixture
def interactions():
    return pd.DataFrame([
        ("u1", "a", "train"),
        ("u1", "b", "train"),
        ("u2", "a", "train"),
        ("u2", "c", "train"),
        ("u3", "a", "train"),
        ("u3", "d", "train"),
        ("u4", "e", "test"),
        ("u5", "e", "val"),
    ], columns=[
        "user_id",
        "item_id",
        "split",
    ])

@pytest.fixture
def items():
    return pd.DataFrame({
        "item_id": ["a", "b", "c", "d", "e"],
        "genres": [
            ["Action"],
            ["Action"],
            ["Sports"],
            ["Simulation"],
            ["Horror"],
        ],
        "tags": [
            ["Multiplayer"],
            ["Multiplayer"],
            ["Singleplayer"],
            ["Singleplayer"],
            ["Singleplayer"],
        ],
    })

@pytest.fixture
def recommendations():

    return pd.DataFrame([
        ("u1", "lightgcn", "c", 1),
        ("u1", "lightgcn", "d", 2),
        ("u2", "lightgcn", "b", 1),
        ("u2", "lightgcn", "e", 2),
    ], columns=[
        "user_id",
        "model",
        "item_id",
        "rank",
    ])

@pytest.fixture
def popularity(interactions, catalog):
    return assign_long_tail_items(
        calculate_training_popularity(
            interactions,
            catalog,
        )
    )

@pytest.fixture
def all_recommendations(recommendations):
    baseline = pd.DataFrame([
        ("u1", "popularity", "c", 1),
        ("u1", "popularity", "d", 2),
        ("u2", "popularity", "b", 1),
        ("u2", "popularity", "d", 2),
    ], columns=[
        "user_id",
        "model",
        "item_id",
        "rank",
    ])

    return pd.concat(
        [recommendations, baseline],
        ignore_index=True,
    )

@pytest.fixture
def evaluation_summary(
    all_recommendations,
    interactions,
    catalog,
    items,
):

    matrix, ids, _ = build_item_feature_matrix(items)
    return evaluate_beyond_accuracy(
        recommendations=all_recommendations,
        interactions=interactions,
        catalog_item_ids=catalog,
        ks=(1, 2),
        item_features=matrix,
        feature_item_ids=ids,
    )

@pytest.fixture
def frequency_results(
    all_recommendations,
    popularity,
):

    frames = []

    for _, group in all_recommendations.groupby("model"):
        for k in (1, 2):
            frequency = calculate_recommendation_frequency(
                select_top_k(group, k),
                popularity,
            )

            frequency["k"] = k
            frames.append(frequency)

    return pd.concat(
        frames,
        ignore_index=True,
    )

def assert_valid_png(path):
    assert path.is_file()
    assert path.stat().st_size > 0
    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

# ============================================================
# RECOMMENDATION VALIDATION TESTS
# ============================================================
def test_validate_recommendations(recommendations):
    validate_recommendations(recommendations)

def test_missing_recommendation_columns(recommendations):
    invalid = recommendations.drop(columns="rank")
    with pytest.raises(
        ValueError,
        match="Missing recommendation columns",
    ):
        validate_recommendations(invalid)

def test_empty_recommendations(recommendations):
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        validate_recommendations(
            recommendations.iloc[:0]
        )

def test_duplicate_recommended_items(recommendations):
    invalid = recommendations.copy()
    invalid.loc[1, "item_id"] = invalid.loc[0, "item_id"]
    with pytest.raises(
        ValueError,
        match="Duplicate recommended items",
    ):
        validate_recommendations(invalid)

def test_invalid_recommendation_ranks(recommendations):
    invalid = recommendations.copy()
    invalid.loc[0, "rank"] = 0
    with pytest.raises(
        ValueError,
        match="positive integers",
    ):
        validate_recommendations(invalid)

def test_nonconsecutive_ranks(recommendations):
    invalid = recommendations.copy()
    invalid.loc[1, "rank"] = 3
    with pytest.raises(
        ValueError,
        match="consecutive",
    ):
        validate_recommendations(invalid)

def test_duplicate_catalog_items():
    with pytest.raises(
        ValueError,
        match="Duplicate catalog item IDs",
    ):
        validate_catalog(["a", "a"])

def test_unknown_recommended_item(
    recommendations,
    catalog,
):

    invalid = recommendations.copy()
    invalid.loc[0, "item_id"] = "unknown"
    with pytest.raises(
        ValueError,
        match="unknown catalog items",
    ):
        validate_recommendation_catalog(
            invalid,
            catalog,
        )

def test_select_top_k(recommendations):
    selected = select_top_k(
        recommendations,
        k=1,
    )

    assert len(selected) == 2
    assert selected["rank"].max() == 1

# ============================================================
# TRAINING POPULARITY TESTS
# ============================================================
def test_training_popularity(
    interactions,
    catalog,
):

    result = calculate_training_popularity(
        interactions,
        catalog,
    ).set_index("item_id")

    assert result.loc["a", "training_popularity"] == 3
    assert result.loc["b", "training_popularity"] == 1
    assert result.loc["e", "training_popularity"] == 0
    assert result["training_popularity"].sum() == 6

def test_popularity_probabilities(
    interactions,
    catalog,
):

    result = calculate_training_popularity(
        interactions,
        catalog,
    )

    assert result["popularity_probability"].sum() == (
        pytest.approx(1.0)
    )

    assert (
        result["popularity_probability"] > 0
    ).all()

def test_duplicate_training_interactions(
    interactions,
    catalog,
):

    duplicated = pd.concat(
        [interactions, interactions],
        ignore_index=True,
    )

    result = calculate_training_popularity(
        duplicated,
        catalog,
    )

    assert result["training_popularity"].sum() == 6

def test_long_tail_assignments(popularity):
    assert (~popularity["is_long_tail"]).sum() == 1
    assert popularity["is_long_tail"].sum() == 4
    assert popularity.iloc[0]["item_id"] == "a"

def test_invalid_long_tail_quantile(popularity):
    with pytest.raises(
        ValueError,
        match="Invalid long-tail quantile",
    ):
        assign_long_tail_items(
            popularity,
            long_tail_quantile=1.5,
        )

# ============================================================
# COVERAGE AND POPULARITY METRIC TESTS
# ============================================================
def test_catalog_coverage(
    recommendations,
    catalog,
):

    result = calculate_catalog_coverage(
        recommendations,
        catalog,
    )

    assert result == pytest.approx(0.8)

def test_popularity_bias(
    recommendations,
    popularity,
):

    result = calculate_popularity_bias(
        recommendations,
        popularity,
    )

    assert result == pytest.approx(0.75)

def test_long_tail_share(
    recommendations,
    popularity,
):

    result = calculate_long_tail_share(
        recommendations,
        popularity,
    )

    assert result == pytest.approx(1.0)

def test_novelty(
    recommendations,
    popularity,
):

    result = calculate_novelty(
        recommendations,
        popularity,
    )

    expected = -np.log2([
        2 / 11,
        2 / 11,
        2 / 11,
        1 / 11,
    ]).mean()

    assert result == pytest.approx(expected)

# ============================================================
# METADATA AND DIVERSITY TESTS
# ============================================================
def test_item_feature_matrix(items):
    matrix, ids, names = build_item_feature_matrix(items)
    assert matrix.shape[0] == 5
    assert len(ids) == 5
    assert matrix.shape[1] == len(names)
    assert "genres:action" in names

def test_identical_item_diversity(items):
    matrix, ids, _ = build_item_feature_matrix(items)
    frame = pd.DataFrame([
        ("u1", "lightgcn", "a", 1),
        ("u1", "lightgcn", "b", 2),
    ], columns=[
        "user_id",
        "model",
        "item_id",
        "rank",
    ])

    result = calculate_diversity(
        frame,
        matrix,
        ids,
    )

    assert result == pytest.approx(0.0)

def test_different_item_diversity(items):
    matrix, ids, _ = build_item_feature_matrix(items)
    frame = pd.DataFrame([
        ("u1", "lightgcn", "a", 1),
        ("u1", "lightgcn", "c", 2),
    ], columns=[
        "user_id",
        "model",
        "item_id",
        "rank",
    ])

    result = calculate_diversity(
        frame,
        matrix,
        ids,
    )

    assert result == pytest.approx(1.0)

def test_single_item_diversity(items, recommendations):
    matrix, ids, _ = build_item_feature_matrix(items)
    selected = select_top_k(
        recommendations,
        k=1,
    )

    result = calculate_diversity(
        selected,
        matrix,
        ids,
    )

    assert np.isnan(result)

# ============================================================
# PERSONALIZATION TESTS
# ============================================================
def test_disjoint_personalization(recommendations):
    result = calculate_personalization(
        recommendations,
    )

    assert result == pytest.approx(1.0)

def test_identical_personalization(recommendations):
    frame = recommendations.copy()
    frame.loc[
        frame["user_id"] == "u2",
        "item_id",
    ] = ["c", "d"]

    result = calculate_personalization(frame)
    assert result == pytest.approx(0.0)

def test_single_user_personalization(recommendations):
    frame = recommendations.loc[
        recommendations["user_id"] == "u1"
    ]

    result = calculate_personalization(frame)
    assert np.isnan(result)

def test_invalid_personalization_sample(recommendations):
    with pytest.raises(
        ValueError,
        match="at least two",
    ):
        calculate_personalization(
            recommendations,
            sample_size=1,
        )

# ============================================================
# FREQUENCY AND INTEGRATION TESTS
# ============================================================
def test_recommendation_frequency(
    recommendations,
    popularity,
):

    result = calculate_recommendation_frequency(
        recommendations,
        popularity,
    ).set_index("item_id")

    assert len(result) == 5
    assert result.loc["a", "recommendation_count"] == 0
    assert result.loc["c", "recommendation_count"] == 1
    assert result["recommendation_count"].sum() == 4
    assert result["recommendation_share"].sum() == (
        pytest.approx(1.0)
    )

def test_evaluate_beyond_accuracy(evaluation_summary):
    assert len(evaluation_summary) == 4
    assert set(evaluation_summary["model"]) == {
        "lightgcn",
        "popularity",
    }

    assert set(evaluation_summary["k"]) == {1, 2}
    assert evaluation_summary["coverage"].between(
        0, 1
    ).all()

    assert evaluation_summary["personalization"].between(
        0, 1
    ).all()

def test_export_beyond_accuracy_results(
    all_recommendations,
    interactions,
    catalog,
    items,
    tmp_path,
):

    matrix, ids, _ = build_item_feature_matrix(items)
    paths = export_beyond_accuracy_results(
        recommendations=all_recommendations,
        interactions=interactions,
        catalog_item_ids=catalog,
        output_dir=tmp_path,
        ks=(1, 2),
        item_features=matrix,
        feature_item_ids=ids,
    )

    assert len(paths) == 3
    assert {path.name for path in paths} == {
        "beyond_accuracy_metrics.csv",
        "training_item_popularity.csv",
        "recommendation_frequency.csv",
    }

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0

# ============================================================
# VISUALIZATION TESTS
# ============================================================
def test_validate_beyond_accuracy_summary(
    evaluation_summary,
):

    validate_beyond_accuracy_summary(
        evaluation_summary
    )

def test_invalid_beyond_accuracy_summary(
    evaluation_summary,
):

    invalid = evaluation_summary.copy()
    invalid.loc[0, "coverage"] = 1.5

    with pytest.raises(
        ValueError,
        match="between zero and one",
    ):
        validate_beyond_accuracy_summary(invalid)

def test_plot_coverage(
    evaluation_summary,
    tmp_path,
):

    path = plot_beyond_accuracy_metric(
        summary=evaluation_summary,
        metric="coverage",
        output_path=tmp_path / "coverage.png",
        ks=(1, 2),
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_recommendation_frequency(
    frequency_results,
    tmp_path,
):

    path = plot_recommendation_frequency(
        frequency=frequency_results,
        output_path=tmp_path / "frequency.png",
        k=2,
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_beyond_accuracy_plots(
    evaluation_summary,
    frequency_results,
    tmp_path,
):

    paths = generate_beyond_accuracy_plots(
        summary=evaluation_summary,
        frequency=frequency_results,
        output_dir=tmp_path,
        ks=(1, 2),
        frequency_k=2,
        dpi=80,
    )

    assert len(paths) == 7
    assert {path.name for path in paths} == {
        "coverage_comparison.png",
        "popularity_bias_comparison.png",
        "long_tail_comparison.png",
        "novelty_comparison.png",
        "diversity_comparison.png",
        "personalization_comparison.png",
        "recommendation_frequency.png",
    }

    for path in paths:
        assert_valid_png(path)