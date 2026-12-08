# Automated tests for archetype analysis and visualization.

import numpy as np
import pandas as pd
import pytest
from archetyperec.evaluation.archetype_analysis import (
    validate_archetype_weights,
    validate_archetype_artifacts,
    load_archetype_artifacts,
    summarize_archetype_weights,
    calculate_membership_entropy,
    summarize_membership_entropy,
    reconstruct_user_embeddings,
    calculate_reconstruction_errors,
    calculate_explained_variance,
    summarize_variance_results,
    calculate_archetype_item_scores,
    identify_top_archetype_items,
    calculate_tag_lift,
    summarize_archetype_tags,
    export_archetype_results,
)

from archetyperec.visualization.archetype_plots import (
    plot_archetype_variance,
    plot_archetype_distribution,
    plot_mean_archetype_weights,
    plot_membership_entropy,
    project_archetype_memberships,
    plot_archetype_corners,
    plot_archetype_tag_lift,
    plot_reconstruction_errors,
    generate_archetype_plots,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def weights():
    return np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.4, 0.3, 0.3],
    ])

@pytest.fixture
def archetypes():
    return np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, -1.0],
    ])

@pytest.fixture
def item_factors():
    return np.array([
        [1.0, 0.0],
        [0.8, 0.1],
        [0.0, 1.0],
        [-1.0, -1.0],
    ])

@pytest.fixture
def item_ids():
    return ["a", "b", "c", "d"]

@pytest.fixture
def items():
    return pd.DataFrame({
        "item_id": ["a", "b", "c", "d"],
        "title": [
            "Action Game A",
            "Action Game B",
            "Sports Game",
            "Strategy Game",
        ],
        "tags": [
            ["Action"],
            ["Action"],
            ["Sports"],
            ["Strategy"],
        ],
    })

@pytest.fixture
def artifacts(
    weights,
    archetypes,
    item_factors,
):

    center = np.array([0.2, 0.3])
    user_factors = (
        weights @ archetypes + center
    )

    return {
        "weights": weights,
        "archetypes": archetypes,
        "center": center,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "variance_explained": 1.0,
    }

@pytest.fixture
def artifact_directory(
    artifacts,
    tmp_path,
):

    np.savez(
        tmp_path / "archetypes.npz",
        A=artifacts["archetypes"],
        S=artifacts["weights"],
        center=artifacts["center"],
        variance_explained=1.0,
    )

    np.savez(
        tmp_path / "embeddings.npz",
        user_factors=artifacts["user_factors"],
        item_factors=artifacts["item_factors"],
    )

    return tmp_path

@pytest.fixture
def top_items(
    archetypes,
    item_factors,
    item_ids,
):

    return identify_top_archetype_items(
        archetypes,
        item_factors,
        item_ids,
        top_n=2,
    )

@pytest.fixture
def tag_lift(top_items, items):
    return calculate_tag_lift(
        top_items,
        items,
    )

@pytest.fixture
def variance_results():
    return pd.DataFrame({
        "k": [3, 4, 5],
        "variance_explained": [
            0.70,
            0.82,
            0.88,
        ],
    })

def assert_valid_png(path):
    assert path.is_file()
    assert path.stat().st_size > 0
    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

# ============================================================
# VALIDATION TESTS
# ============================================================
def test_validate_archetype_weights(weights):
    result = validate_archetype_weights(weights)
    assert result.shape == (4, 3)

def test_negative_archetype_weights(weights):
    invalid = weights.copy()
    invalid[0, 0] = -0.1
    with pytest.raises(
        ValueError,
        match="Negative archetype weights",
    ):
        validate_archetype_weights(invalid)

def test_invalid_weight_sum(weights):
    invalid = weights.copy()
    invalid[0, 0] = 0.5
    with pytest.raises(
        ValueError,
        match="sum to one",
    ):
        validate_archetype_weights(invalid)

def test_nonfinite_archetype_weights(weights):
    invalid = weights.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(
        ValueError,
        match="Non-finite",
    ):
        validate_archetype_weights(invalid)

def test_validate_archetype_artifacts(artifacts):
    validate_archetype_artifacts(
        artifacts["archetypes"],
        artifacts["weights"],
        artifacts["user_factors"],
        artifacts["item_factors"],
        artifacts["center"],
    )

def test_mismatched_player_counts(artifacts):
    with pytest.raises(
        ValueError,
        match="Player counts do not match",
    ):
        validate_archetype_artifacts(
            artifacts["archetypes"],
            artifacts["weights"],
            artifacts["user_factors"][:2],
            artifacts["item_factors"],
            artifacts["center"],
        )

def test_load_archetype_artifacts(
    artifact_directory,
):

    result = load_archetype_artifacts(
        artifact_directory
    )

    assert result["weights"].shape == (4, 3)
    assert result["archetypes"].shape == (3, 2)
    assert result["variance_explained"] == 1.0

# ============================================================
# DISTRIBUTION AND ENTROPY TESTS
# ============================================================
def test_summarize_archetype_weights(weights):
    result = summarize_archetype_weights(weights)
    assert len(result) == 3
    assert result["dominant_users"].sum() == 4
    assert result["mean_weight"].sum() == (
        pytest.approx(1.0)
    )

    assert result["dominant_share"].sum() == (
        pytest.approx(1.0)
    )

def test_specialized_membership_entropy():
    weights = np.array([
        [1.0, 0.0, 0.0],
    ])

    result = calculate_membership_entropy(weights)
    assert result[0] == pytest.approx(0.0)

def test_uniform_membership_entropy():
    weights = np.array([
        [1 / 3, 1 / 3, 1 / 3],
    ])

    result = calculate_membership_entropy(weights)
    assert result[0] == pytest.approx(1.0)

def test_summarize_membership_entropy(weights):
    result = summarize_membership_entropy(weights)
    assert len(result) == 1
    assert result.iloc[0]["n_users"] == 4
    assert 0 <= result.iloc[0]["mean_entropy"] <= 1

# ============================================================
# RECONSTRUCTION TESTS
# ============================================================
def test_reconstruct_user_embeddings(artifacts):
    result = reconstruct_user_embeddings(
        artifacts["weights"],
        artifacts["archetypes"],
        artifacts["center"],
    )

    np.testing.assert_allclose(
        result,
        artifacts["user_factors"],
    )

def test_reconstruction_errors(artifacts):
    result = calculate_reconstruction_errors(
        artifacts["user_factors"],
        artifacts["weights"],
        artifacts["archetypes"],
        artifacts["center"],
    )

    np.testing.assert_allclose(
        result,
        np.zeros(4),
    )

def test_perfect_explained_variance(artifacts):
    result = calculate_explained_variance(
        artifacts["user_factors"],
        artifacts["user_factors"],
    )

    assert result == pytest.approx(1.0)

def test_zero_explained_variance(artifacts):
    original = artifacts["user_factors"]
    reconstructed = np.tile(
        original.mean(axis=0),
        (len(original), 1),
    )

    result = calculate_explained_variance(
        original,
        reconstructed,
    )

    assert result == pytest.approx(0.0)

def test_summarize_variance_results(
    variance_results,
):

    result = summarize_variance_results(
        variance_results
    )

    assert result["k"].tolist() == [3, 4, 5]

def test_duplicate_variance_counts(
    variance_results,
):

    invalid = pd.concat(
        [variance_results, variance_results],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate archetype counts",
    ):
        summarize_variance_results(invalid)

# ============================================================
# ITEM PROFILE AND TAG-LIFT TESTS
# ============================================================
def test_archetype_item_scores(
    archetypes,
    item_factors,
):

    result = calculate_archetype_item_scores(
        archetypes,
        item_factors,
    )

    assert result.shape == (3, 4)
    assert result[0, 0] == pytest.approx(1.0)

def test_top_archetype_items(top_items):
    assert len(top_items) == 6
    selected = top_items.loc[
        top_items["archetype"] == "Archetype 1"
    ]

    assert selected["item_id"].tolist() == [
        "a",
        "b",
    ]

def test_tag_lift(tag_lift):
    selected = tag_lift.loc[
        (tag_lift["archetype"] == "Archetype 1")
        & (tag_lift["tag"] == "action")
    ]

    assert len(selected) == 1
    assert selected.iloc[0]["lift"] == (
        pytest.approx(2.0)
    )

def test_distinctive_archetype_tags(tag_lift):
    result = summarize_archetype_tags(tag_lift)
    assert not result.empty
    assert (result["lift"] > 1).all()

def test_export_archetype_results(
    artifacts,
    item_ids,
    items,
    tmp_path,
):

    paths = export_archetype_results(
        artifacts,
        item_ids,
        items,
        tmp_path,
        top_n=2,
    )

    assert len(paths) == 6
    assert {path.name for path in paths} == {
        "archetype_distribution.csv",
        "membership_entropy.csv",
        "archetype_variance.csv",
        "archetype_top_games.csv",
        "archetype_tag_lift.csv",
        "archetype_distinctive_tags.csv",
    }

    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0

# ============================================================
# CORNER PROJECTION TESTS
# ============================================================
def test_corner_projection(weights):
    positions, corners = (
        project_archetype_memberships(weights)
    )

    assert positions.shape == (4, 2)
    assert corners.shape == (3, 2)

def test_pure_membership_corner():
    positions, corners = (
        project_archetype_memberships(
            np.eye(3)
        )
    )

    np.testing.assert_allclose(
        positions,
        corners,
    )

def test_uniform_membership_projection():
    weights = np.array([
        [1 / 3, 1 / 3, 1 / 3],
    ])

    positions, _ = (
        project_archetype_memberships(weights)
    )

    np.testing.assert_allclose(
        positions,
        np.zeros((1, 2)),
        atol=1e-10,
    )

# ============================================================
# VISUALIZATION TESTS
# ============================================================
def test_plot_archetype_variance(
    variance_results,
    tmp_path,
):

    path = plot_archetype_variance(
        variance_results,
        tmp_path / "variance.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_archetype_distribution(
    weights,
    tmp_path,
):

    path = plot_archetype_distribution(
        weights,
        tmp_path / "distribution.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_mean_archetype_weights(
    weights,
    tmp_path,
):

    path = plot_mean_archetype_weights(
        weights,
        tmp_path / "weights.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_membership_entropy(
    weights,
    tmp_path,
):

    path = plot_membership_entropy(
        weights,
        tmp_path / "entropy.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_archetype_corners(
    weights,
    tmp_path,
):

    path = plot_archetype_corners(
        weights,
        tmp_path / "corners.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_archetype_tag_lift(
    tag_lift,
    tmp_path,
):

    path = plot_archetype_tag_lift(
        tag_lift,
        tmp_path / "tag_lift.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_reconstruction_errors(
    artifacts,
    tmp_path,
):

    path = plot_reconstruction_errors(
        artifacts["user_factors"],
        artifacts["weights"],
        artifacts["archetypes"],
        artifacts["center"],
        tmp_path / "errors.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_archetype_plots(
    artifacts,
    tag_lift,
    tmp_path,
):

    paths = generate_archetype_plots(
        artifacts,
        tag_lift,
        tmp_path,
        dpi=80,
    )

    assert len(paths) == 7
    assert {path.name for path in paths} == {
        "archetype_variance_explained.png",
        "archetype_distribution.png",
        "archetype_mean_weights.png",
        "archetype_membership_entropy.png",
        "archetype_corners.png",
        "archetype_tag_lift.png",
        "archetype_reconstruction_errors.png",
    }

    for path in paths:
        assert_valid_png(path)