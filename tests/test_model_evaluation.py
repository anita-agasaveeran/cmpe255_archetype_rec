# Tests for reusable per-user model evaluation

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from archetyperec.evaluation.model_evaluation import (
    SavedEmbeddingModel,
    load_saved_embedding_model,
    validate_evaluation_inputs,
    evaluate_model_per_user,
    verify_model_metrics,
    combine_model_evaluations,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def evaluation_data():
    user_ids = np.array(["u1", "u2"])

    item_ids = np.array([
        "i1", "i2", "i3", "i4", "i5"
    ])

    truth = sp.csr_matrix([
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.float32)

    exclude = sp.csr_matrix([
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
    ], dtype=np.float32)

    return truth, exclude, user_ids, item_ids

@pytest.fixture
def model():
    user_factors = np.eye(
        2,
        dtype=np.float32,
    )

    item_factors = np.array([
        [10, 10],
        [9, 6],
        [8, 9],
        [7, 8],
        [6, 7],
    ], dtype=np.float32)

    return SavedEmbeddingModel(
        user_factors,
        item_factors,
        name="lightgcn",
    )

@pytest.fixture
def evaluated(model, evaluation_data):
    return evaluate_model_per_user(
        model,
        *evaluation_data,
        ks=(1, 2),
    )

@pytest.fixture
def saved_run(tmp_path, model, evaluation_data):
    _, _, user_ids, item_ids = evaluation_data

    np.savez(
        tmp_path / "ids.npz",
        user_ids=user_ids,
        item_ids=item_ids,
    )

    np.savez(
        tmp_path / "embeddings.npz",
        user_factors=model.user_factors,
        item_factors=model.item_factors,
    )

    return tmp_path

# ============================================================
# SAVED EMBEDDING MODEL TESTS
# ============================================================
def test_saved_embedding_model(model):
    assert model.name == "lightgcn"
    assert model.user_factors.shape == (2, 2)
    assert model.item_factors.shape == (5, 2)

def test_embedding_scores(model):
    scores = model.score(np.array([0, 1]))
    assert scores.shape == (2, 5)
    assert scores[0, 1] == 9
    assert scores[1, 2] == 9

def test_invalid_embedding_dimensions():
    with pytest.raises(ValueError):
        SavedEmbeddingModel(
            np.ones((2, 3)),
            np.ones((5, 2)),
        )

def test_non_matrix_embeddings():
    with pytest.raises(ValueError):
        SavedEmbeddingModel(
            np.ones(3),
            np.ones((5, 3)),
        )

def test_empty_embeddings():
    with pytest.raises(ValueError):
        SavedEmbeddingModel(
            np.empty((0, 2)),
            np.ones((5, 2)),
        )

def test_non_finite_embeddings():
    with pytest.raises(ValueError):
        SavedEmbeddingModel(
            np.array([[np.nan, 1]]),
            np.ones((5, 2)),
        )

# ============================================================
# ARTIFACT LOADING TESTS
# ============================================================
def test_load_saved_embedding_model(
    saved_run,
    evaluation_data,
):

    _, _, user_ids, item_ids = evaluation_data
    loaded = load_saved_embedding_model(
        saved_run,
        user_ids,
        item_ids,
        "lightgcn",
    )

    assert loaded.name == "lightgcn"
    assert loaded.user_factors.shape == (2, 2)

def test_mismatched_saved_user_ids(
    saved_run,
    evaluation_data,
):
    _, _, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        load_saved_embedding_model(
            saved_run,
            user_ids[::-1],
            item_ids,
            "lightgcn",
        )

def test_mismatched_saved_item_ids(
    saved_run,
    evaluation_data,
):

    _, _, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        load_saved_embedding_model(
            saved_run,
            user_ids,
            item_ids[::-1],
            "lightgcn",
        )

# ============================================================
# INPUT VALIDATION TESTS
# ============================================================
def test_valid_evaluation_inputs(evaluation_data):
    truth, exclude, ks, users = (
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(2, 1),
        )
    )

    assert truth.shape == exclude.shape
    assert ks == (1, 2)
    assert len(users) == 2

def test_dense_truth_matrix(evaluation_data):
    truth, exclude, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth.toarray(),
            exclude,
            user_ids,
            item_ids,
            ks=(1, 2),
        )

def test_mismatched_matrix_shapes(evaluation_data):
    truth, _, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth,
            sp.csr_matrix((3, 5)),
            user_ids,
            item_ids,
            ks=(1, 2),
        )

def test_mismatched_identifier_count(evaluation_data):
    truth, exclude, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth,
            exclude,
            user_ids[:1],
            item_ids,
            ks=(1, 2),
        )

def test_duplicate_identifiers(evaluation_data):
    truth, exclude, _, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth,
            exclude,
            ["u1", "u1"],
            item_ids,
            ks=(1, 2),
        )

def test_missing_identifiers(evaluation_data):
    truth, exclude, _, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth,
            exclude,
            ["u1", None],
            item_ids,
            ks=(1, 2),
        )

def test_overlapping_test_interactions(evaluation_data):
    truth, _, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            truth,
            truth.copy(),
            user_ids,
            item_ids,
            ks=(1, 2),
        )

def test_empty_k_values(evaluation_data):
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(),
        )

def test_duplicate_k_values(evaluation_data):
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(1, 1),
        )

def test_invalid_k_values(evaluation_data):
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(0, 2),
        )

def test_k_exceeds_catalog(evaluation_data):
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(6,),
        )

def test_insufficient_eligible_items(evaluation_data):
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            *evaluation_data,
            ks=(5,),
        )

def test_no_test_interactions(evaluation_data):
    _, exclude, user_ids, item_ids = evaluation_data
    with pytest.raises(ValueError):
        validate_evaluation_inputs(
            sp.csr_matrix((2, 5)),
            exclude,
            user_ids,
            item_ids,
            ks=(1, 2),
        )

# ============================================================
# PER-USER EVALUATION TESTS
# ============================================================
def test_per_user_metric_shape(evaluated):
    metrics, _ = evaluated
    assert metrics.shape == (2, 10)

def test_recommendation_shape(evaluated):
    _, recommendations = evaluated
    assert recommendations.shape == (4, 4)

def test_perfect_top_one_metrics(evaluated):
    metrics, _ = evaluated
    for metric in (
        "recall@1",
        "precision@1",
        "hit@1",
        "ndcg@1",
    ):

        assert (metrics[metric] == 1).all()

def test_precision_at_two(evaluated):
    metrics, _ = evaluated
    assert (metrics["precision@2"] == 0.5).all()

def test_excluded_items_not_recommended(evaluated):
    _, recommendations = evaluated
    assert "i1" not in set(
        recommendations["item_id"]
    )


def test_recommendation_ranks(evaluated):
    _, recommendations = evaluated
    for _, group in recommendations.groupby("user_id"):
        assert group["rank"].tolist() == [1, 2]

def test_batch_size_consistency(
    model,
    evaluation_data,
):

    metrics_a, recs_a = evaluate_model_per_user(
        model,
        *evaluation_data,
        ks=(1, 2),
        batch_users=1,
    )

    metrics_b, recs_b = evaluate_model_per_user(
        model,
        *evaluation_data,
        ks=(1, 2),
        batch_users=2,
    )

    pd.testing.assert_frame_equal(
        metrics_a,
        metrics_b,
    )

    pd.testing.assert_frame_equal(
        recs_a,
        recs_b,
    )

def test_invalid_batch_size(model, evaluation_data):
    with pytest.raises(ValueError):
        evaluate_model_per_user(
            model,
            *evaluation_data,
            ks=(1, 2),
            batch_users=0,
        )

def test_invalid_model_score_shape(evaluation_data):
    class InvalidModel:
        def score(self, users):
            return np.ones((len(users), 2))

    with pytest.raises(ValueError):
        evaluate_model_per_user(
            InvalidModel(),
            *evaluation_data,
            ks=(1, 2),
        )

def test_non_finite_model_scores(evaluation_data):
    class InvalidModel:
        def score(self, users):
            return np.full(
                (len(users), 5),
                np.nan,
            )

    with pytest.raises(ValueError):
        evaluate_model_per_user(
            InvalidModel(),
            *evaluation_data,
            ks=(1, 2),
        )

# ============================================================
# METRIC VERIFICATION TESTS
# ============================================================
def test_verify_matching_metrics(evaluated):
    metrics, _ = evaluated
    original = metrics.drop(
        columns=["user_id", "model"]
    ).mean().to_dict()

    original["n_users"] = 2
    verification = verify_model_metrics(
        metrics,
        original,
        ks=(1, 2),
    )

    assert len(verification) == 8
    assert verification["passed"].all()

def test_verify_mismatched_metrics(evaluated):
    metrics, _ = evaluated
    original = metrics.drop(
        columns=["user_id", "model"]
    ).mean().to_dict()

    original["recall@1"] = 0.5
    verification = verify_model_metrics(
        metrics,
        original,
        ks=(1, 2),
    )

    assert not verification["passed"].all()

def test_missing_original_metric(evaluated):
    metrics, _ = evaluated
    with pytest.raises(ValueError):
        verify_model_metrics(
            metrics,
            {},
            ks=(1, 2),
        )

def test_mismatched_original_user_count(evaluated):
    metrics, _ = evaluated
    with pytest.raises(ValueError):
        verify_model_metrics(
            metrics,
            {"n_users": 3},
            ks=(1, 2),
        )

# ============================================================
# CROSS-MODEL INTEGRATION TESTS
# ============================================================
def test_combine_model_evaluations(evaluated):
    metrics, recommendations = evaluated
    baseline_metrics = metrics.assign(
        model="popularity"
    )

    baseline_recommendations = recommendations.assign(
        model="popularity"
    )

    combined_metrics, combined_recs = (
        combine_model_evaluations(
            [metrics, baseline_metrics],
            [recommendations, baseline_recommendations],
            ks=(1, 2),
        )
    )

    assert len(combined_metrics) == 4
    assert len(combined_recs) == 8
    assert set(combined_metrics["model"]) == {
        "lightgcn",
        "popularity",
    }

def test_empty_model_evaluations():
    with pytest.raises(ValueError):
        combine_model_evaluations(
            [],
            [],
            ks=(1, 2),
        )

def test_mismatched_frame_counts(evaluated):
    metrics, recommendations = evaluated
    with pytest.raises(ValueError):
        combine_model_evaluations(
            [metrics, metrics],
            [recommendations],
            ks=(1, 2),
        )

def test_mismatched_model_names(evaluated):
    metrics, recommendations = evaluated
    with pytest.raises(ValueError):
        combine_model_evaluations(
            [metrics],
            [recommendations.assign(model="svd")],
            ks=(1, 2),
        )

def test_mismatched_model_users(evaluated):
    metrics, recommendations = evaluated
    baseline_metrics = metrics.assign(
        model="popularity"
    ).iloc[:1]

    baseline_recommendations = recommendations.assign(
        model="popularity"
    )

    with pytest.raises(ValueError):
        combine_model_evaluations(
            [metrics, baseline_metrics],
            [recommendations, baseline_recommendations],
            ks=(1, 2),
        )

def test_incomplete_recommendation_lists(evaluated):
    metrics, recommendations = evaluated
    incomplete = recommendations.loc[
        recommendations["rank"] == 1
    ]

    with pytest.raises(ValueError):
        combine_model_evaluations(
            [metrics],
            [incomplete],
            ks=(1, 2),
        )