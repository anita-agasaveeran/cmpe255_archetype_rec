# Tests for recommendation failure analysis

import numpy as np
import pandas as pd
import pytest

from archetyperec.evaluation.failure_analysis import (
    identify_failed_recommendations,
    summarize_failure_rates,
    merge_failure_segments,
    summarize_segment_failures,
    identify_popularity_only_recommendations,
    analyze_light_player_failures,
    compare_successful_and_failed_players,
    select_failure_cases,
    export_failure_results,
)

from archetyperec.visualization.failure_plots import (
    validate_failure_summary,
    plot_failure_rate_comparison,
    plot_failure_rate_by_k,
    plot_segment_failure_rates,
    plot_light_player_popularity_bias,
    plot_success_vs_failure,
    generate_failure_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def per_user_metrics():
    records = []
    outcomes = {
        "popularity": [0, 0, 1, 1],
        "lightgcn": [0, 1, 1, 1],
    }

    for model, hits in outcomes.items():
        for index, hit in enumerate(hits):
            record = {
                "user_id": f"u{index + 1}",
                "model": model,
            }

            for k in (10, 20, 50):
                record[f"hit@{k}"] = hit
                record[f"recall@{k}"] = hit * 0.5
                record[f"precision@{k}"] = hit / k
                record[f"ndcg@{k}"] = hit * 0.4

            records.append(record)

    return pd.DataFrame(records)

@pytest.fixture
def segments():
    return pd.DataFrame({
        "user_id": ["u1", "u2", "u3", "u4"],
        "interaction_count": [5, 8, 15, 25],
        "activity_segment": [
            "light",
            "light",
            "moderate",
            "heavy",
        ],
        "popularity_segment": [
            "niche",
            "mainstream",
            "moderate",
            "mainstream",
        ],
        "dominant_archetype": [
            "A1",
            "A2",
            "A1",
            "A2",
        ],
    })

@pytest.fixture
def item_popularity():
    return pd.DataFrame({
        "item_id": [
            f"i{i}"
            for i in range(1, 61)
        ],
        "is_long_tail": [
            i > 20
            for i in range(1, 61)
        ],
    })

@pytest.fixture
def recommendations():
    records = []
    for model in ("popularity", "lightgcn"):
        for user in ("u1", "u2", "u3", "u4"):
            start = (
                1
                if model == "popularity"
                else 11
            )

            for rank in range(1, 21):
                records.append({
                    "model": model,
                    "user_id": user,
                    "item_id": f"i{start + rank - 1}",
                    "rank": rank,
                })

    return pd.DataFrame(records)

# ============================================================
# FAILURE IDENTIFICATION
# ============================================================
def test_identify_failed_recommendations(
    per_user_metrics,
):

    result = identify_failed_recommendations(
        per_user_metrics
    )

    assert len(result) == 8
    assert result["failed"].sum() == 3

def test_failure_outcome_labels(
    per_user_metrics,
):

    result = identify_failed_recommendations(
        per_user_metrics
    )

    assert set(result["outcome"]) == {
        "Success",
        "Failure",
    }

def test_failure_does_not_modify_input(
    per_user_metrics,
):

    original = per_user_metrics.copy(deep=True)
    identify_failed_recommendations(
        per_user_metrics
    )

    pd.testing.assert_frame_equal(
        original,
        per_user_metrics,
    )

def test_invalid_binary_hit(
    per_user_metrics,
):

    per_user_metrics["hit@20"] = (
        per_user_metrics["hit@20"].astype(float)
    )

    per_user_metrics.loc[0, "hit@20"] = 0.5
    with pytest.raises(ValueError):
        identify_failed_recommendations(
            per_user_metrics
        )

def test_missing_hit_column(
    per_user_metrics,
):

    frame = per_user_metrics.drop(
        columns="hit@20"
    )

    with pytest.raises(ValueError):
        identify_failed_recommendations(frame)


def test_invalid_k(
    per_user_metrics,
):

    with pytest.raises(ValueError):
        identify_failed_recommendations(
            per_user_metrics,
            k=0,
        )

def test_numeric_string_hits(
    per_user_metrics,
):

    per_user_metrics["hit@20"] = (
        per_user_metrics["hit@20"].astype(str)
    )

    result = identify_failed_recommendations(
        per_user_metrics
    )

    assert result["failed"].sum() == 3

# ============================================================
# MODEL FAILURE RATES
# ============================================================
def test_summarize_failure_rates(
    per_user_metrics,
):

    result = summarize_failure_rates(
        per_user_metrics
    )

    assert len(result) == 6

def test_popularity_failure_rate(
    per_user_metrics,
):

    result = summarize_failure_rates(
        per_user_metrics
    )

    row = result.loc[
        (result["model"] == "popularity")
        & (result["k"] == 20)
    ].iloc[0]

    assert row["failure_rate"] == pytest.approx(0.5)

def test_lightgcn_failure_rate(
    per_user_metrics,
):

    result = summarize_failure_rates(
        per_user_metrics
    )

    row = result.loc[
        (result["model"] == "lightgcn")
        & (result["k"] == 20)
    ].iloc[0]

    assert row["failure_rate"] == pytest.approx(0.25)

def test_success_failure_rates_sum_to_one(
    per_user_metrics,
):

    result = summarize_failure_rates(
        per_user_metrics
    )

    assert np.allclose(
        result["success_rate"]
        + result["failure_rate"],
        1,
    )

def test_empty_k_values(
    per_user_metrics,
):

    with pytest.raises(ValueError):
        summarize_failure_rates(
            per_user_metrics,
            ks=(),
        )

def test_duplicate_k_values(
    per_user_metrics,
):

    with pytest.raises(ValueError):
        summarize_failure_rates(
            per_user_metrics,
            ks=(20, 20),
        )

# ============================================================
# PLAYER SEGMENTS
# ============================================================
def test_merge_failure_segments(
    per_user_metrics,
    segments,
):

    result = merge_failure_segments(
        per_user_metrics,
        segments,
    )

    assert len(result) == 8
    assert "activity_segment" in result.columns

def test_missing_player_segment(
    per_user_metrics,
    segments,
):

    with pytest.raises(ValueError):
        merge_failure_segments(
            per_user_metrics,
            segments.iloc[:-1],
        )

def test_duplicate_player_segments(
    per_user_metrics,
    segments,
):

    duplicate = pd.concat([
        segments,
        segments.iloc[[0]],
    ])

    with pytest.raises(ValueError):
        merge_failure_segments(
            per_user_metrics,
            duplicate,
        )

def test_overlapping_segment_columns(
    per_user_metrics,
    segments,
):

    segments["model"] = "lightgcn"
    with pytest.raises(ValueError):
        merge_failure_segments(
            per_user_metrics,
            segments,
        )

def test_activity_failure_summary(
    per_user_metrics,
    segments,
):

    result = summarize_segment_failures(
        per_user_metrics,
        segments,
        "activity_segment",
    )

    assert len(result) == 6

def test_invalid_segment_column(
    per_user_metrics,
    segments,
):

    with pytest.raises(ValueError):
        summarize_segment_failures(
            per_user_metrics,
            segments,
            "unknown_segment",
        )

# ============================================================
# POPULARITY-ONLY RECOMMENDATIONS
# ============================================================
def test_popularity_only_recommendations(
    recommendations,
    item_popularity,
):

    result = identify_popularity_only_recommendations(
        recommendations,
        item_popularity,
    )

    popularity = result.loc[
        result["model"] == "popularity"
    ]

    assert popularity["popular_only"].all()

def test_mixed_popularity_recommendations(
    recommendations,
    item_popularity,
):

    result = identify_popularity_only_recommendations(
        recommendations,
        item_popularity,
    )

    lightgcn = result.loc[
        result["model"] == "lightgcn"
    ]

    assert not lightgcn["popular_only"].any()
    assert np.allclose(
        lightgcn["popular_share"],
        0.5,
    )

def test_missing_popularity_data(
    recommendations,
    item_popularity,
):

    with pytest.raises(ValueError):
        identify_popularity_only_recommendations(
            recommendations,
            item_popularity.iloc[:10],
        )

def test_incomplete_recommendation_list(
    recommendations,
    item_popularity,
):

    with pytest.raises(ValueError):
        identify_popularity_only_recommendations(
            recommendations.iloc[:-1],
            item_popularity,
        )

def test_numeric_string_ranks(
    recommendations,
    item_popularity,
):

    recommendations["rank"] = (
        recommendations["rank"].astype(str)
    )

    result = identify_popularity_only_recommendations(
        recommendations,
        item_popularity,
    )

    assert len(result) == 8
    assert (
        result["n_recommendations"] == 20
    ).all()

def test_duplicate_popularity_items(
    recommendations,
    item_popularity,
):

    duplicate = pd.concat([
        item_popularity,
        item_popularity.iloc[[0]],
    ])

    with pytest.raises(ValueError):
        identify_popularity_only_recommendations(
            recommendations,
            duplicate,
        )

# ============================================================
# LIGHT PLAYER FAILURES
# ============================================================
def test_light_player_failure_analysis(
    per_user_metrics,
    recommendations,
    segments,
    item_popularity,
):

    result = analyze_light_player_failures(
        per_user_metrics,
        recommendations,
        segments,
        item_popularity,
    )

    assert len(result) == 2
    assert (
        result["n_light_players"] == 2
    ).all()

def test_light_player_popularity_rate(
    per_user_metrics,
    recommendations,
    segments,
    item_popularity,
):

    result = analyze_light_player_failures(
        per_user_metrics,
        recommendations,
        segments,
        item_popularity,
    )

    row = result.loc[
        result["model"] == "popularity"
    ].iloc[0]

    assert row["popular_only_rate"] == 1
    assert row["failed_popular_only_rate"] == 1

def test_no_light_players(
    per_user_metrics,
    recommendations,
    segments,
    item_popularity,
):

    segments["activity_segment"] = "heavy"
    result = analyze_light_player_failures(
        per_user_metrics,
        recommendations,
        segments,
        item_popularity,
    )

    assert result.empty
    assert "model" in result.columns
    assert "failure_rate" in result.columns
    assert "popular_only_rate" in result.columns

# ============================================================
# SUCCESS VS FAILURE
# ============================================================
def test_success_vs_failure(
    per_user_metrics,
    segments,
):

    result = compare_successful_and_failed_players(
        per_user_metrics,
        segments,
    )

    assert len(result) == 4
    assert "mean_interaction_count" in result.columns

def test_failed_player_activity(
    per_user_metrics,
    segments,
):

    result = compare_successful_and_failed_players(
        per_user_metrics,
        segments,
    )

    row = result.loc[
        (result["model"] == "popularity")
        & (result["outcome"] == "Failure")
    ].iloc[0]

    assert row["mean_interaction_count"] == 6.5

# ============================================================
# FAILURE CASE SELECTION
# ============================================================
def test_select_failure_cases(
    per_user_metrics,
    segments,
):

    result = select_failure_cases(
        per_user_metrics,
        segments,
        max_cases=1,
    )

    assert len(result) == 2
    assert result["failed"].all()

def test_invalid_max_cases(
    per_user_metrics,
    segments,
):

    with pytest.raises(ValueError):
        select_failure_cases(
            per_user_metrics,
            segments,
            max_cases=0,
        )

# ============================================================
# CSV EXPORT
# ============================================================
def test_export_failure_results(
    per_user_metrics,
    segments,
    recommendations,
    item_popularity,
    tmp_path,
):

    paths = export_failure_results(
        per_user_metrics,
        segments,
        tmp_path,
        recommendations=recommendations,
        item_popularity=item_popularity,
    )

    assert len(paths) == 6
    assert all(
        path.exists()
        for path in paths
    )

    for path in paths:
        frame = pd.read_csv(path)
        assert "user_id" not in frame.columns

def test_export_without_recommendations(
    per_user_metrics,
    segments,
    tmp_path,
):

    paths = export_failure_results(
        per_user_metrics,
        segments,
        tmp_path,
    )

    assert len(paths) == 5

def test_incomplete_export_inputs(
    per_user_metrics,
    segments,
    recommendations,
    tmp_path,
):

    with pytest.raises(ValueError):
        export_failure_results(
            per_user_metrics,
            segments,
            tmp_path,
            recommendations=recommendations,
        )

def test_invalid_primary_k(
    per_user_metrics,
    segments,
    tmp_path,
):

    with pytest.raises(ValueError):
        export_failure_results(
            per_user_metrics,
            segments,
            tmp_path,
            ks=(10, 20),
            primary_k=50,
        )

# ============================================================
# VISUALIZATION TESTS
# ============================================================
def test_validate_failure_summary(
    per_user_metrics,
):

    frame = summarize_failure_rates(
        per_user_metrics
    )

    validate_failure_summary(frame)

def test_invalid_failure_rate(
    per_user_metrics,
):

    frame = summarize_failure_rates(
        per_user_metrics
    )

    frame.loc[0, "failure_rate"] = 1.5
    with pytest.raises(ValueError):
        validate_failure_summary(frame)

def test_plot_failure_rate_comparison(
    per_user_metrics,
    tmp_path,
):

    frame = summarize_failure_rates(
        per_user_metrics
    )

    path = plot_failure_rate_comparison(
        frame,
        tmp_path / "comparison.png",
        dpi=80,
    )

    assert path.exists()
    assert path.stat().st_size > 0

def test_plot_failure_rate_by_k(
    per_user_metrics,
    tmp_path,
):

    frame = summarize_failure_rates(
        per_user_metrics
    )

    path = plot_failure_rate_by_k(
        frame,
        tmp_path / "failure_by_k.png",
        dpi=80,
    )

    assert path.exists()

def test_plot_segment_failure_rates(
    per_user_metrics,
    segments,
    tmp_path,
):

    frame = summarize_segment_failures(
        per_user_metrics,
        segments,
        "activity_segment",
    )

    path = plot_segment_failure_rates(
        frame,
        tmp_path / "segments.png",
        title="Activity Failure Rates",
        dpi=80,
    )

    assert path.exists()

def test_plot_light_player_popularity_bias(
    per_user_metrics,
    recommendations,
    segments,
    item_popularity,
    tmp_path,
):

    frame = analyze_light_player_failures(
        per_user_metrics,
        recommendations,
        segments,
        item_popularity,
    )

    path = plot_light_player_popularity_bias(
        frame,
        tmp_path / "light_players.png",
        dpi=80,
    )

    assert path.exists()

def test_plot_success_vs_failure(
    per_user_metrics,
    segments,
    tmp_path,
):

    frame = compare_successful_and_failed_players(
        per_user_metrics,
        segments,
    )

    path = plot_success_vs_failure(
        frame,
        tmp_path / "outcomes.png",
        dpi=80,
    )

    assert path.exists()

def test_generate_failure_plots(
    per_user_metrics,
    segments,
    recommendations,
    item_popularity,
    tmp_path,
):

    export_failure_results(
        per_user_metrics,
        segments,
        tmp_path,
        recommendations=recommendations,
        item_popularity=item_popularity,
    )

    paths = generate_failure_plots(
        tmp_path,
        dpi=80,
    )

    assert len(paths) == 7
    assert all(
        path.exists()
        and path.stat().st_size > 0
        for path in paths
    )