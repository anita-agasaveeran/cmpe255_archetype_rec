# Tests for dimensionality reduction and visualization."""

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_blobs
from archetyperec.evaluation.dimensionality_reduction import (
    validate_component_count,
    validate_projection,
    fit_pca,
    calculate_pca_variance,
    fit_tsne,
    fit_umap,
    calculate_reconstruction_metrics,
    compare_archetypes_with_pca,
    compare_dimensionality_methods,
    export_dimensionality_results,
)

from archetyperec.visualization.dimensionality_plots import (
    plot_pca_explained_variance,
    plot_dimensionality_projection,
    plot_dimensionality_comparison,
    plot_archetypes_vs_pca,
    generate_dimensionality_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture(scope="module")
def player_data():
    embeddings, labels, centers = make_blobs(
        n_samples=90,
        centers=3,
        n_features=8,
        cluster_std=0.35,
        random_state=42,
        return_centers=True,
    )

    weights = np.eye(3)[labels]
    center = embeddings.mean(axis=0)
    archetypes = centers - center

    assert embeddings.shape == (90, 8)
    assert weights.shape == (90, 3)
    assert archetypes.shape == (3, 8)

    return embeddings, weights, archetypes, center

@pytest.fixture(scope="module")
def comparison(player_data):
    embeddings, weights, _, _ = player_data
    return compare_dimensionality_methods(
        embeddings,
        weights,
        tsne_perplexity=15,
        umap_n_neighbors=10,
    )

@pytest.fixture(scope="module")
def reconstruction_results(player_data):
    embeddings, weights, archetypes, center = player_data
    return compare_archetypes_with_pca(
        embeddings,
        weights,
        archetypes,
        center,
    )

def assert_valid_png(path):
    assert path.is_file()
    assert path.stat().st_size > 0
    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

# ============================================================
# VALIDATION TESTS
# ============================================================
def test_validate_component_count(player_data):
    embeddings, _, _, _ = player_data
    assert validate_component_count(
        2,
        embeddings,
    ) == 2

def test_invalid_component_count(player_data):
    embeddings, _, _, _ = player_data
    with pytest.raises(ValueError):
        validate_component_count(
            100,
            embeddings,
        )

def test_validate_projection():
    projection = np.zeros((90, 2))
    result = validate_projection(
        projection,
        90,
    )

    assert result.shape == (90, 2)

def test_invalid_projection_shape():
    with pytest.raises(ValueError):
        validate_projection(
            np.zeros((90, 3)),
            90,
        )

def test_non_finite_projection():
    projection = np.zeros((90, 2))
    projection[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_projection(
            projection,
            90,
        )

# ============================================================
# PCA TESTS
# ============================================================
def test_fit_pca(player_data):
    embeddings, _, _, _ = player_data
    result = fit_pca(embeddings)
    assert result["projection"].shape == (90, 2)
    assert len(result["explained_variance"]) == 2
    assert np.isfinite(result["projection"]).all()

def test_pca_variance(player_data):
    embeddings, _, _, _ = player_data
    result = calculate_pca_variance(
        embeddings
    )

    assert len(result) == 8
    assert result["explained_variance"].sum() == (
        pytest.approx(1.0)
    )

    assert result["cumulative_variance"].iloc[-1] == (
        pytest.approx(1.0)
    )

def test_pca_cumulative_variance(player_data):
    embeddings, _, _, _ = player_data
    result = calculate_pca_variance(
        embeddings
    )

    assert (
        np.diff(result["cumulative_variance"]) >= 0
    ).all()

def test_constant_embeddings():
    with pytest.raises(ValueError):
        calculate_pca_variance(
            np.ones((90, 8))
        )

# ============================================================
# T-SNE TESTS
# ============================================================
def test_fit_tsne(player_data):
    embeddings, _, _, _ = player_data
    result = fit_tsne(
        embeddings,
        perplexity=15,
    )

    assert result.shape == (90, 2)
    assert np.isfinite(result).all()

def test_invalid_tsne_perplexity(player_data):
    embeddings, _, _, _ = player_data
    with pytest.raises(ValueError):
        fit_tsne(
            embeddings,
            perplexity=100,
        )

# ============================================================
# UMAP TESTS
# ============================================================
def test_fit_umap(player_data):
    embeddings, _, _, _ = player_data
    result = fit_umap(
        embeddings,
        n_neighbors=10,
    )

    assert result.shape == (90, 2)
    assert np.isfinite(result).all()

def test_invalid_umap_neighbors(player_data):
    embeddings, _, _, _ = player_data
    with pytest.raises(ValueError):
        fit_umap(
            embeddings,
            n_neighbors=1,
        )

def test_invalid_umap_distance(player_data):
    embeddings, _, _, _ = player_data
    with pytest.raises(ValueError):
        fit_umap(
            embeddings,
            min_dist=-0.1,
        )

# ============================================================
# RECONSTRUCTION TESTS
# ============================================================
def test_perfect_reconstruction(player_data):
    embeddings, _, _, _ = player_data
    result = calculate_reconstruction_metrics(
        embeddings,
        embeddings,
    )

    assert result["explained_variance"] == (
        pytest.approx(1.0)
    )

    assert result["mse"] == 0
    assert result["rmse"] == 0
    assert result["mean_reconstruction_error"] == 0

def test_invalid_reconstruction_shape(player_data):
    embeddings, _, _, _ = player_data
    with pytest.raises(ValueError):
        calculate_reconstruction_metrics(
            embeddings,
            embeddings[:-1],
        )

def test_compare_archetypes_with_pca(
    reconstruction_results,
):

    assert len(reconstruction_results) == 2
    assert set(
        reconstruction_results["method"]
    ) == {
        "archetypal_analysis",
        "pca",
    }

    assert (
        reconstruction_results["effective_dimensions"] == 2
    ).all()

    assert (
        reconstruction_results["rmse"] >= 0
    ).all()

def test_reconstruction_variance(
    reconstruction_results,
):

    assert np.isfinite(
        reconstruction_results["explained_variance"]
    ).all()

    assert (
        reconstruction_results["explained_variance"]
        <= 1.0 + 1e-8
    ).all()

# ============================================================
# COMPLETE COMPARISON TESTS
# ============================================================
def test_compare_dimensionality_methods(comparison):
    assert set(
        comparison["projections"]
    ) == {
        "pca",
        "tsne",
        "umap",
    }

    for projection in comparison["projections"].values():
        assert projection.shape == (90, 2)
        assert np.isfinite(projection).all()

def test_projection_sample_alignment(player_data):
    embeddings, weights, _, _ = player_data
    result = compare_dimensionality_methods(
        embeddings,
        weights,
        methods=("pca",),
        sample_size=30,
    )

    indices = result["sample_indices"]
    assert len(indices) == 30
    assert np.array_equal(
        result["sampled_embeddings"],
        embeddings[indices],
    )

    assert np.array_equal(
        result["dominant_labels"],
        np.argmax(weights[indices], axis=1),
    )

def test_unknown_dimensionality_method(player_data):
    embeddings, weights, _, _ = player_data
    with pytest.raises(ValueError):
        compare_dimensionality_methods(
            embeddings,
            weights,
            methods=("unknown",),
        )

def test_duplicate_methods(player_data):
    embeddings, weights, _, _ = player_data
    with pytest.raises(ValueError):
        compare_dimensionality_methods(
            embeddings,
            weights,
            methods=("pca", "pca"),
        )

def test_mismatched_weights(player_data):
    embeddings, weights, _, _ = player_data
    with pytest.raises(ValueError):
        compare_dimensionality_methods(
            embeddings,
            weights[:-1],
        )

# ============================================================
# CSV EXPORT TESTS
# ============================================================
def test_export_dimensionality_results(
    comparison,
    reconstruction_results,
    tmp_path,
):

    paths = export_dimensionality_results(
        comparison,
        reconstruction_results,
        tmp_path,
    )

    expected = {
        "pca_explained_variance.csv",
        "archetypes_vs_pca.csv",
        "pca_projection.csv",
        "tsne_projection.csv",
        "umap_projection.csv",
    }

    assert len(paths) == 5
    assert {
        path.name for path in paths
    } == expected

    for path in paths:

        assert path.is_file()
        assert path.stat().st_size > 0

    projection = pd.read_csv(
        tmp_path / "pca_projection.csv"
    )

    assert len(projection) == 90

# ============================================================
# VISUALIZATION TESTS
# ============================================================
def test_plot_pca_variance(
    comparison,
    tmp_path,
):

    path = plot_pca_explained_variance(
        comparison["pca_variance"],
        tmp_path / "variance.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_pca_projection(
    comparison,
    tmp_path,
):

    path = plot_dimensionality_projection(
        comparison["projections"]["pca"],
        comparison["dominant_labels"],
        "pca",
        tmp_path / "pca.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_tsne_projection(
    comparison,
    tmp_path,
):

    path = plot_dimensionality_projection(
        comparison["projections"]["tsne"],
        comparison["dominant_labels"],
        "tsne",
        tmp_path / "tsne.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_umap_projection(
    comparison,
    tmp_path,
):

    path = plot_dimensionality_projection(
        comparison["projections"]["umap"],
        comparison["dominant_labels"],
        "umap",
        tmp_path / "umap.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_dimensionality_comparison(
    comparison,
    tmp_path,
):

    path = plot_dimensionality_comparison(
        comparison,
        tmp_path / "comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_archetypes_vs_pca(
    reconstruction_results,
    tmp_path,
):

    path = plot_archetypes_vs_pca(
        reconstruction_results,
        tmp_path / "reconstruction.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_dimensionality_plots(
    comparison,
    reconstruction_results,
    tmp_path,
):

    paths = generate_dimensionality_plots(
        comparison,
        reconstruction_results,
        tmp_path,
        dpi=80,
    )

    expected = {
        "pca_explained_variance.png",
        "pca_projection.png",
        "tsne_projection.png",
        "umap_projection.png",
        "dimensionality_comparison.png",
        "archetypes_vs_pca.png",
    }

    assert len(paths) == 6
    assert {
        path.name for path in paths
    } == expected

    for path in paths:
        assert_valid_png(path)