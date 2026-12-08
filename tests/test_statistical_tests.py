# Automated tests for Part C statistical evaluation.

import numpy as np
import pandas as pd
import pytest

from archetyperec.evaluation.statistical_tests import (
    validate_scores,
    bootstrap_confidence_interval,
    paired_wilcoxon_test,
    holm_correction,
    align_model_scores,
    summarize_confidence_intervals,
    compare_models_statistically,
    export_statistical_results,
)

# ============================================================
# STATISTICAL TEST FIXTURES
# ============================================================
@pytest.fixture
def reference_scores():
    # Create controlled reference model scores.
    return np.array([
        0.30, 0.40, 0.50, 0.35, 0.45,
        0.55, 0.60, 0.42, 0.48, 0.52,
    ])

@pytest.fixture
def baseline_scores():
    # Create controlled baseline model scores.
    return np.array([
        0.20, 0.30, 0.40, 0.25, 0.35,
        0.45, 0.50, 0.32, 0.38, 0.42,
    ])

@pytest.fixture
def per_user_metrics():
    # Create controlled per-user results for four models.
    models = {
        "popularity": 0.10,
        "itemknn": 0.20,
        "svd": 0.15,
        "lightgcn": 0.30,
    }

    rows = []

    for model, base_score in models.items():
        for index in range(20):
            score = base_score + index * 0.005
            row = {
                "user_id": f"user_{index}",
                "model": model,
            }

            for k in (10, 20, 50):
                row[f"recall@{k}"] = score
                row[f"precision@{k}"] = score / 2
                row[f"hit@{k}"] = float(index % 3 != 0)
                row[f"ndcg@{k}"] = score

            rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# SCORE VALIDATION TESTS
# ============================================================
def test_validate_scores():
    scores = validate_scores([0.1, 0.5, 0.9])

    assert isinstance(scores, np.ndarray)
    assert np.allclose(scores, [0.1, 0.5, 0.9])

def test_empty_scores():
    with pytest.raises(
        ValueError,
        match="Scores cannot be empty",
    ):
        validate_scores([])

def test_invalid_score_dimensions():
    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        validate_scores([[0.1, 0.2], [0.3, 0.4]])

def test_non_finite_scores():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        validate_scores([0.2, np.nan, 0.5])

def test_scores_outside_valid_range():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        validate_scores([0.2, 1.5])

# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL TESTS
# ============================================================
def test_bootstrap_confidence_interval(reference_scores):
    result = bootstrap_confidence_interval(
        reference_scores,
        n_bootstrap=500,
        random_seed=42,
    )

    assert result["mean"] == pytest.approx(0.457)
    assert result["ci_lower"] <= result["mean"]
    assert result["mean"] <= result["ci_upper"]
    assert result["confidence_level"] == 0.95
    assert result["n_users"] == 10
    assert result["n_bootstrap"] == 500

def test_bootstrap_reproducibility(reference_scores):
    first = bootstrap_confidence_interval(
        reference_scores,
        n_bootstrap=500,
        random_seed=42,
    )

    second = bootstrap_confidence_interval(
        reference_scores,
        n_bootstrap=500,
        random_seed=42,
    )

    assert first == second

def test_bootstrap_constant_scores():
    result = bootstrap_confidence_interval(
        [0.5, 0.5, 0.5, 0.5],
        n_bootstrap=100,
    )

    assert result["mean"] == pytest.approx(0.5)
    assert result["ci_lower"] == pytest.approx(0.5)
    assert result["ci_upper"] == pytest.approx(0.5)

def test_bootstrap_insufficient_scores():
    with pytest.raises(
        ValueError,
        match="At least two scores",
    ):
        bootstrap_confidence_interval([0.5])

def test_invalid_confidence_level(reference_scores):
    with pytest.raises(
        ValueError,
        match="Invalid confidence level",
    ):
        bootstrap_confidence_interval(
            reference_scores,
            confidence_level=1.5,
        )

def test_invalid_bootstrap_samples(reference_scores):
    with pytest.raises(
        ValueError,
        match="Bootstrap samples must be positive",
    ):
        bootstrap_confidence_interval(
            reference_scores,
            n_bootstrap=0,
        )

# ============================================================
# PAIRED WILCOXON TESTS
# ============================================================
def test_paired_wilcoxon_test(
    reference_scores,
    baseline_scores,
):
    result = paired_wilcoxon_test(
        reference_scores,
        baseline_scores,
    )

    assert result["reference_mean"] == pytest.approx(0.457)
    assert result["baseline_mean"] == pytest.approx(0.357)
    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["p_value"] < 0.05
    assert result["n_users"] == 10

def test_wilcoxon_identical_scores(reference_scores):
    result = paired_wilcoxon_test(
        reference_scores,
        reference_scores,
    )

    assert result["statistic"] == 0.0
    assert result["p_value"] == 1.0
    assert result["mean_difference"] == 0.0

def test_wilcoxon_unequal_lengths():
    with pytest.raises(
        ValueError,
        match="equal lengths",
    ):
        paired_wilcoxon_test(
            [0.2, 0.3],
            [0.1, 0.2, 0.3],
        )

def test_wilcoxon_insufficient_pairs():
    with pytest.raises(
        ValueError,
        match="At least two paired scores",
    ):
        paired_wilcoxon_test(
            [0.5],
            [0.3],
        )

def test_wilcoxon_invalid_alternative(
    reference_scores,
    baseline_scores,
):
    with pytest.raises(
        ValueError,
        match="Invalid test alternative",
    ):
        paired_wilcoxon_test(
            reference_scores,
            baseline_scores,
            alternative="invalid",
        )

def test_wilcoxon_zero_baseline():
    result = paired_wilcoxon_test(
        [0.2, 0.3, 0.4, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    )

    assert result["baseline_mean"] == 0.0
    assert np.isnan(result["relative_improvement_pct"])

# ============================================================
# HOLM CORRECTION TESTS
# ============================================================
def test_holm_correction():
    adjusted = holm_correction([
        0.01,
        0.04,
        0.03,
    ])

    assert np.allclose(
        adjusted,
        [0.03, 0.06, 0.06],
    )

def test_holm_correction_single_value():
    adjusted = holm_correction([0.04])
    assert np.allclose(adjusted, [0.04])

def test_holm_correction_bounds():
    adjusted = holm_correction([
        0.4,
        0.7,
        0.9,
    ])

    assert np.all(adjusted >= 0)
    assert np.all(adjusted <= 1)

def test_holm_correction_invalid_values():
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        holm_correction([0.01, 1.5])

# ============================================================
# PER-USER ALIGNMENT TESTS
# ============================================================
def test_align_model_scores(per_user_metrics):
    aligned = align_model_scores(
        frame=per_user_metrics,
        reference_model="lightgcn",
        baseline_model="itemknn",
        metric="ndcg@20",
    )

    assert len(aligned) == 20
    assert set(aligned.columns) == {
        "user_id",
        "reference_score",
        "baseline_score",
    }

    assert aligned["user_id"].is_unique
    assert np.allclose(
        aligned["reference_score"]
        - aligned["baseline_score"],
        0.1,
    )

def test_align_shuffled_users(per_user_metrics):
    shuffled = per_user_metrics.sample(
        frac=1,
        random_state=42,
    )

    aligned = align_model_scores(
        frame=shuffled,
        reference_model="lightgcn",
        baseline_model="itemknn",
        metric="ndcg@20",
    )

    assert len(aligned) == 20
    assert np.allclose(
        aligned["reference_score"]
        - aligned["baseline_score"],
        0.1,
    )

def test_align_mismatched_users(per_user_metrics):
    frame = per_user_metrics.loc[
        ~(
            (per_user_metrics["model"] == "itemknn")
            & (per_user_metrics["user_id"] == "user_0")
        )
    ]

    with pytest.raises(
        ValueError,
        match="different evaluation users",
    ):
        align_model_scores(
            frame=frame,
            reference_model="lightgcn",
            baseline_model="itemknn",
            metric="ndcg@20",
        )

def test_align_duplicate_users(per_user_metrics):
    frame = pd.concat(
        [
            per_user_metrics,
            per_user_metrics.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate user IDs",
    ):
        align_model_scores(
            frame=frame,
            reference_model="lightgcn",
            baseline_model="popularity",
            metric="ndcg@20",
        )

def test_align_missing_model(per_user_metrics):
    with pytest.raises(
        ValueError,
        match="Model scores are missing",
    ):
        align_model_scores(
            frame=per_user_metrics,
            reference_model="lightgcn",
            baseline_model="unknown_model",
            metric="ndcg@20",
        )

# ============================================================
# STATISTICAL SUMMARY TESTS
# ============================================================
def test_summarize_confidence_intervals(per_user_metrics):
    summary = summarize_confidence_intervals(
        frame=per_user_metrics,
        n_bootstrap=100,
        random_seed=42,
    )

    assert len(summary) == 48
    assert set(summary["model"]) == {
        "popularity",
        "itemknn",
        "svd",
        "lightgcn",
    }

    assert set(summary["k"]) == {10, 20, 50}
    assert (summary["n_users"] == 20).all()
    assert (
        summary["ci_lower"] <= summary["ci_upper"]
    ).all()

    assert summary["ci_lower"].between(0, 1).all()
    assert summary["ci_upper"].between(0, 1).all()

def test_compare_models_statistically(per_user_metrics):
    summary = compare_models_statistically(
        frame=per_user_metrics,
        reference_model="lightgcn",
    )

    assert len(summary) == 36
    assert set(summary["baseline_model"]) == {
        "popularity",
        "itemknn",
        "svd",
    }

    assert (summary["reference_model"] == "lightgcn").all()
    assert (summary["n_users"] == 20).all()
    assert (summary["correction"] == "holm").all()
    assert summary["p_value"].between(0, 1).all()
    assert summary["adjusted_p_value"].between(0, 1).all()
    assert (
        summary["adjusted_p_value"]
        >= summary["p_value"]
    ).all()

    ndcg_results = summary.loc[
        summary["metric"] == "ndcg"
    ]

    assert (ndcg_results["mean_difference"] > 0).all()
    assert ndcg_results["significant"].all()

    hit_results = summary.loc[
        summary["metric"] == "hit"
    ]

    assert not hit_results["significant"].any()

def test_invalid_significance_level(per_user_metrics):
    with pytest.raises(
        ValueError,
        match="Invalid significance level",
    ):
        compare_models_statistically(
            frame=per_user_metrics,
            significance_level=1.5,
        )

def test_missing_statistical_baseline(per_user_metrics):
    with pytest.raises(
        ValueError,
        match="Missing models",
    ):
        compare_models_statistically(
            frame=per_user_metrics,
            baseline_models=("unknown_model",),
        )

# ============================================================
# STATISTICAL EXPORT TESTS
# ============================================================
def test_export_statistical_results(
    per_user_metrics,
    tmp_path,
):
    paths = export_statistical_results(
        frame=per_user_metrics,
        output_dir=tmp_path,
        n_bootstrap=100,
    )

    assert len(paths) == 2
    assert {path.name for path in paths} == {
        "confidence_intervals.csv",
        "statistical_significance.csv",
    }

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0

def test_export_confidence_interval_rows(
    per_user_metrics,
    tmp_path,
):
    export_statistical_results(
        frame=per_user_metrics,
        output_dir=tmp_path,
        n_bootstrap=100,
    )

    result = pd.read_csv(
        tmp_path / "confidence_intervals.csv"
    )

    assert len(result) == 48
    assert {
        "model",
        "metric",
        "k",
        "mean",
        "ci_lower",
        "ci_upper",
    }.issubset(result.columns)

    assert (
        result["ci_lower"] <= result["ci_upper"]
    ).all()

    assert result["ci_lower"].between(0, 1).all()
    assert result["ci_upper"].between(0, 1).all()

def test_export_statistical_significance_rows(
    per_user_metrics,
    tmp_path,
):
    export_statistical_results(
        frame=per_user_metrics,
        output_dir=tmp_path,
        n_bootstrap=100,
    )

    result = pd.read_csv(
        tmp_path / "statistical_significance.csv"
    )

    assert len(result) == 36
    assert {
        "reference_model",
        "baseline_model",
        "metric_at_k",
        "p_value",
        "adjusted_p_value",
        "significant",
    }.issubset(result.columns)

    assert result["p_value"].between(0, 1).all()
    assert result["adjusted_p_value"].between(
        0, 1
    ).all()

    assert (
        result["adjusted_p_value"]
        >= result["p_value"]
    ).all()