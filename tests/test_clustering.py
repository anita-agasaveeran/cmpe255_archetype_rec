# Automated tests for Part C clustering.

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_blobs
from archetyperec.evaluation.clustering import (
    validate_embeddings,
    validate_cluster_count,
    validate_cluster_labels,
    sample_embeddings,
    assign_archetype_clusters,
    fit_kmeans,
    fit_gaussian_mixture,
    fit_ward_clustering,
    fit_hdbscan,
    evaluate_clustering,
    summarize_cluster_sizes,
    calculate_kmeans_elbow,
    compare_clustering_methods,
    export_clustering_results,
)

from archetyperec.visualization.clustering_plots import (
    validate_clustering_results,
    plot_clustering_metric,
    plot_clustering_comparison,
    plot_cluster_sizes,
    plot_kmeans_elbow,
    generate_clustering_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def player_data():
    embeddings, labels = make_blobs(
        n_samples=90,
        centers=3,
        n_features=4,
        cluster_std=0.35,
        random_state=42,
    )

    weights = np.eye(3)[labels]

    assert embeddings.shape == (90, 4)
    assert labels.shape == (90,)
    assert weights.shape == (90, 3)

    return embeddings, labels, weights

@pytest.fixture
def comparison(player_data):
    embeddings, _, weights = player_data
    return compare_clustering_methods(
        embeddings,
        weights,
        hdbscan_min_cluster_size=5,
    )

@pytest.fixture
def elbow_results(player_data):
    embeddings, _, _ = player_data

    return calculate_kmeans_elbow(
        embeddings,
        k_values=(2, 3, 4),
    )

def assert_valid_png(path):
    assert path.is_file()
    assert path.stat().st_size > 0
    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

# ============================================================
# VALIDATION TESTS
# ============================================================
def test_validate_embeddings(player_data):
    embeddings, _, _ = player_data
    result = validate_embeddings(
        embeddings
    )

    assert result.shape == (90, 4)

def test_invalid_embedding_dimensions():
    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        validate_embeddings([1, 2, 3])

def test_insufficient_embeddings():
    with pytest.raises(
        ValueError,
        match="At least three",
    ):
        validate_embeddings(
            [[1, 2], [3, 4]]
        )

def test_non_finite_embeddings():
    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        validate_embeddings([
            [1, 2],
            [3, np.nan],
            [5, 6],
        ])

def test_invalid_cluster_count():
    with pytest.raises(ValueError):
        validate_cluster_count(1, 90)

def test_invalid_label_length():
    with pytest.raises(
        ValueError,
        match="must match",
    ):
        validate_cluster_labels(
            [0, 1],
            90,
        )

def test_invalid_cluster_labels():
    with pytest.raises(ValueError):
        validate_cluster_labels(
            [0, -2, 1],
            3,
        )

# ============================================================
# SAMPLING TESTS
# ============================================================
def test_sample_embeddings(player_data):
    embeddings, _, _ = player_data
    sampled, indices = sample_embeddings(
        embeddings,
        sample_size=30,
    )

    assert sampled.shape == (30, 4)
    assert len(indices) == 30
    assert len(np.unique(indices)) == 30
    assert np.array_equal(
        sampled,
        embeddings[indices],
    )

def test_sampling_reproducibility(player_data):
    embeddings, _, _ = player_data
    first, first_indices = sample_embeddings(
        embeddings,
        sample_size=30,
        random_seed=42,
    )

    second, second_indices = sample_embeddings(
        embeddings,
        sample_size=30,
        random_seed=42,
    )

    assert np.array_equal(first, second)
    assert np.array_equal(
        first_indices,
        second_indices,
    )

def test_sample_all_embeddings(player_data):
    embeddings, _, _ = player_data
    sampled, indices = sample_embeddings(
        embeddings,
        sample_size=5000,
    )

    assert np.array_equal(
        sampled,
        embeddings,
    )

    assert len(indices) == 90

# ============================================================
# CLUSTERING ALGORITHM TESTS
# ============================================================
def test_assign_archetype_clusters(player_data):
    _, labels, weights = player_data
    result = assign_archetype_clusters(
        weights
    )

    assert np.array_equal(
        result,
        labels,
    )

def test_fit_kmeans(player_data):
    embeddings, _, _ = player_data
    labels, inertia = fit_kmeans(
        embeddings,
        k=3,
    )

    assert len(labels) == 90
    assert len(np.unique(labels)) == 3
    assert inertia >= 0

def test_fit_gaussian_mixture(player_data):
    embeddings, _, _ = player_data
    labels = fit_gaussian_mixture(
        embeddings,
        k=3,
    )

    assert len(labels) == 90
    assert len(np.unique(labels)) == 3

def test_fit_ward_clustering(player_data):
    embeddings, _, _ = player_data
    labels = fit_ward_clustering(
        embeddings,
        k=3,
    )

    assert len(labels) == 90
    assert len(np.unique(labels)) == 3

def test_fit_hdbscan(player_data):
    embeddings, _, _ = player_data
    labels = fit_hdbscan(
        embeddings,
        min_cluster_size=5,
    )

    assert len(labels) == 90
    assert (labels >= -1).all()

def test_invalid_hdbscan_size(player_data):
    embeddings, _, _ = player_data
    with pytest.raises(ValueError):
        fit_hdbscan(
            embeddings,
            min_cluster_size=1,
        )

# ============================================================
# CLUSTERING METRIC TESTS
# ============================================================
def test_evaluate_clustering(player_data):
    embeddings, labels, _ = player_data
    result = evaluate_clustering(
        embeddings,
        labels,
    )

    assert result["n_clusters"] == 3
    assert result["n_samples"] == 90
    assert result["coverage"] == 1.0
    assert result["n_noise"] == 0
    assert -1 <= result["silhouette"] <= 1
    assert result["davies_bouldin"] >= 0
    assert result["calinski_harabasz"] >= 0

def test_evaluate_noise_points(player_data):
    embeddings, labels, _ = player_data
    labels = labels.copy()
    labels[:10] = -1
    result = evaluate_clustering(
        embeddings,
        labels,
    )

    assert result["n_noise"] == 10
    assert result["n_clustered"] == 80
    assert result["coverage"] == pytest.approx(
        80 / 90
    )

    assert result["noise_share"] == pytest.approx(
        10 / 90
    )

    mask = labels != -1
    expected = evaluate_clustering(
        embeddings[mask],
        labels[mask],
    )

    assert result["silhouette"] == pytest.approx(
        expected["silhouette"]
    )

def test_evaluate_single_cluster(player_data):
    embeddings, _, _ = player_data
    labels = np.zeros(90, dtype=int)
    result = evaluate_clustering(
        embeddings,
        labels,
    )

    assert result["n_clusters"] == 1
    assert np.isnan(result["silhouette"])
    assert np.isnan(result["davies_bouldin"])

def test_evaluate_all_noise(player_data):
    embeddings, _, _ = player_data
    labels = np.full(90, -1)
    result = evaluate_clustering(
        embeddings,
        labels,
    )

    assert result["n_clusters"] == 0
    assert result["coverage"] == 0
    assert result["noise_share"] == 1
    assert np.isnan(result["silhouette"])

# ============================================================
# CLUSTER SIZE TESTS
# ============================================================
def test_summarize_cluster_sizes():
    labels = [0, 0, 1, 1, 1, -1]
    result = summarize_cluster_sizes(
        labels,
        method="hdbscan",
    )

    assert len(result) == 3
    assert result["n_users"].sum() == 6
    assert result["user_share"].sum() == (
        pytest.approx(1.0)
    )

    noise = result.loc[
        result["is_noise"]
    ]

    assert noise.iloc[0]["n_users"] == 1

# ============================================================
# ELBOW ANALYSIS TESTS
# ============================================================
def test_calculate_kmeans_elbow(elbow_results):
    assert len(elbow_results) == 3
    assert elbow_results["k"].tolist() == [
        2, 3, 4
    ]

    assert (
        elbow_results["inertia"] >= 0
    ).all()

    assert (
        elbow_results.iloc[1]["inertia"]
        <= elbow_results.iloc[0]["inertia"]
    )

def test_duplicate_elbow_counts(player_data):
    embeddings, _, _ = player_data
    with pytest.raises(
        ValueError,
        match="unique",
    ):
        calculate_kmeans_elbow(
            embeddings,
            k_values=(2, 2, 3),
        )

# ============================================================
# COMPLETE COMPARISON TESTS
# ============================================================
def test_compare_clustering_methods(comparison):
    metrics = comparison["metrics"]
    assert len(metrics) == 5
    assert set(metrics["method"]) == {
        "archetypal_analysis",
        "kmeans",
        "gaussian_mixture",
        "ward",
        "hdbscan",
    }

    assert (
        metrics["n_samples"] == 90
    ).all()

    assert len(comparison["assignments"]) == 5

def test_comparison_sample_alignment(player_data):
    embeddings, _, weights = player_data
    result = compare_clustering_methods(
        embeddings,
        weights,
        sample_size=30,
        hdbscan_min_cluster_size=5,
    )

    indices = result["sample_indices"]
    assert len(indices) == 30
    assert np.array_equal(
        result["assignments"]["archetypal_analysis"],
        np.argmax(weights[indices], axis=1),
    )

def test_mismatched_archetype_weights(player_data):
    embeddings, _, weights = player_data
    with pytest.raises(
        ValueError,
        match="must match",
    ):
        compare_clustering_methods(
            embeddings,
            weights[:-1],
        )

def test_unknown_clustering_method(player_data):
    embeddings, _, weights = player_data
    with pytest.raises(
        ValueError,
        match="Unknown clustering methods",
    ):
        compare_clustering_methods(
            embeddings,
            weights,
            methods=("unknown",),
        )

def test_export_clustering_results(
    comparison,
    elbow_results,
    tmp_path,
):
    paths = export_clustering_results(
        comparison,
        elbow_results,
        tmp_path,
    )

    assert len(paths) == 3
    assert {path.name for path in paths} == {
        "clustering_metrics.csv",
        "cluster_sizes.csv",
        "kmeans_elbow.csv",
    }

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0

    metrics = pd.read_csv(
        tmp_path / "clustering_metrics.csv"
    )

    assert len(metrics) == 5

# ============================================================
# VISUALIZATION TESTS
# ============================================================
def test_validate_clustering_results(comparison):
    result = validate_clustering_results(
        comparison["metrics"]
    )

    assert len(result) == 5

def test_missing_clustering_columns(comparison):
    invalid = comparison["metrics"].drop(
        columns="silhouette"
    )

    with pytest.raises(
        ValueError,
        match="Missing clustering columns",
    ):
        validate_clustering_results(invalid)


def test_plot_clustering_metric(
    comparison,
    tmp_path,
):
    path = plot_clustering_metric(
        frame=comparison["metrics"],
        metric="silhouette",
        output_path=tmp_path / "silhouette.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_clustering_comparison(
    comparison,
    tmp_path,
):
    path = plot_clustering_comparison(
        frame=comparison["metrics"],
        output_path=tmp_path / "comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_cluster_sizes(
    comparison,
    tmp_path,
):
    path = plot_cluster_sizes(
        frame=comparison["cluster_sizes"],
        output_path=tmp_path / "sizes.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_kmeans_elbow(
    elbow_results,
    tmp_path,
):
    path = plot_kmeans_elbow(
        frame=elbow_results,
        output_path=tmp_path / "elbow.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_clustering_plots(
    comparison,
    elbow_results,
    tmp_path,
):
    paths = generate_clustering_plots(
        comparison,
        elbow_results,
        tmp_path,
        dpi=80,
    )

    expected = {
        "clustering_silhouette.png",
        "clustering_davies_bouldin.png",
        "clustering_calinski_harabasz.png",
        "clustering_comparison.png",
        "cluster_size_distribution.png",
        "kmeans_elbow.png",
    }

    assert len(paths) == 6
    assert {path.name for path in paths} == expected

    for path in paths:
        assert_valid_png(path)