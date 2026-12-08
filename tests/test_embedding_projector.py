# Tests for the TensorBoard game embedding projector.

import numpy as np
import pandas as pd
import pytest

from archetyperec.visualization.embedding_projector import (
    validate_game_embeddings,
    format_metadata_value,
    align_game_metadata,
    calculate_game_archetype_affinities,
    prepare_projector_metadata,
    load_projector_artifacts,
    write_embedding_projector,
    validate_projector_outputs,
    generate_game_embedding_projector,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def game_data():
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.8, 0.2, 0.0],
        [0.1, 0.9, 0.0],
        [0.0, 0.2, 0.8],
    ])

    item_ids = np.array([
        "1000",
        "1001",
        "1002",
        "1003",
        "1004",
        "1005",
    ])

    items = pd.DataFrame({
        "item_id": item_ids,
        "title": [
            "Action Game",
            "Strategy Game",
            "Sports Game",
            "Action Adventure",
            "Strategy Simulator",
            "Sports Simulator",
        ],
        "genres": [
            ["Action"],
            ["Strategy"],
            ["Sports"],
            ["Action", "Adventure"],
            ["Strategy", "Simulation"],
            ["Sports", "Simulation"],
        ],
        "tags": [
            ["Multiplayer"],
            ["Singleplayer"],
            ["Multiplayer"],
            ["Adventure"],
            ["Simulation"],
            ["Sports"],
        ],
        "developer": ["Studio A"] * 6,
        "publisher": ["Publisher A"] * 6,
        "price": [19.99] * 6,
        "release_date": ["2020-01-01"] * 6,
    })

    archetypes = np.eye(3)
    return (
        embeddings,
        item_ids,
        items,
        archetypes,
    )

@pytest.fixture
def prepared_metadata(game_data):
    embeddings, item_ids, items, archetypes = (
        game_data
    )

    return prepare_projector_metadata(
        item_ids,
        items,
        embeddings,
        archetypes,
    )

@pytest.fixture
def artifact_dir(
    game_data,
    tmp_path,
):

    embeddings, item_ids, items, archetypes = (
        game_data
    )

    run_dir = tmp_path / "artifacts"
    run_dir.mkdir()
    np.savez(
        run_dir / "embeddings.npz",
        item_factors=embeddings,
    )

    np.savez(
        run_dir / "ids.npz",
        item_ids=item_ids,
    )

    np.savez(
        run_dir / "archetypes.npz",
        A=archetypes,
    )

    items.to_parquet(
        run_dir / "items.parquet",
        index=False,
    )

    return run_dir

@pytest.fixture
def projector_result(
    game_data,
    prepared_metadata,
    tmp_path,
):

    embeddings, _, _, _ = game_data
    return write_embedding_projector(
        embeddings,
        prepared_metadata,
        tmp_path / "projector",
    )

# ============================================================
# EMBEDDING VALIDATION TESTS
# ============================================================
def test_validate_game_embeddings(game_data):
    embeddings, item_ids, _, _ = game_data
    matrix, ids = validate_game_embeddings(
        embeddings,
        item_ids,
    )

    assert matrix.shape == (6, 3)
    assert len(ids) == 6

def test_invalid_embedding_dimensions():

    with pytest.raises(ValueError):
        validate_game_embeddings(
            [1, 2, 3],
            ["1000"],
        )

def test_non_finite_embeddings(game_data):
    embeddings, item_ids, _, _ = game_data
    embeddings[0, 0] = np.nan

    with pytest.raises(ValueError):
        validate_game_embeddings(
            embeddings,
            item_ids,
        )

def test_mismatched_game_ids(game_data):
    embeddings, item_ids, _, _ = game_data

    with pytest.raises(ValueError):
        validate_game_embeddings(
            embeddings,
            item_ids[:-1],
        )

def test_duplicate_game_ids(game_data):
    embeddings, item_ids, _, _ = game_data
    item_ids[1] = item_ids[0]

    with pytest.raises(ValueError):
        validate_game_embeddings(
            embeddings,
            item_ids,
        )

def test_missing_game_ids(game_data):
    embeddings, item_ids, _, _ = game_data
    item_ids = item_ids.astype(object)
    item_ids[0] = None

    with pytest.raises(ValueError):
        validate_game_embeddings(
            embeddings,
            item_ids,
        )

# ============================================================
# METADATA FORMATTING TESTS
# ============================================================
def test_format_string():
    assert format_metadata_value(
        "Action"
    ) == "Action"

def test_format_list():
    assert format_metadata_value(
        ["Action", "Adventure"]
    ) == "Action, Adventure"

def test_format_array():
    assert format_metadata_value(
        np.array(["Sports", "Simulation"])
    ) == "Sports, Simulation"

def test_format_missing_values():
    assert format_metadata_value(
        None
    ) == "Unknown"

    assert format_metadata_value(
        np.nan
    ) == "Unknown"

    assert format_metadata_value(
        ""
    ) == "Unknown"

def test_format_special_characters():
    result = format_metadata_value(
        "Game\tTitle\nExample\r"
    )

    assert "\t" not in result
    assert "\n" not in result
    assert "\r" not in result

# ============================================================
# METADATA ALIGNMENT TESTS
# ============================================================
def test_align_game_metadata(game_data):
    _, item_ids, items, _ = game_data
    shuffled = items.sample(
        frac=1,
        random_state=42,
    )

    result = align_game_metadata(
        item_ids,
        shuffled,
    )

    assert result["item_id"].tolist() == (
        item_ids.tolist()
    )

def test_missing_metadata(game_data):
    _, item_ids, items, _ = game_data
    with pytest.raises(ValueError):
        align_game_metadata(
            item_ids,
            items.iloc[:-1],
        )

def test_duplicate_metadata(game_data):
    _, item_ids, items, _ = game_data
    duplicate = pd.concat(
        [items, items.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        align_game_metadata(
            item_ids,
            duplicate,
        )

def test_missing_metadata_id_column(game_data):
    _, item_ids, items, _ = game_data
    with pytest.raises(ValueError):
        align_game_metadata(
            item_ids,
            items.drop(columns="item_id"),
        )

# ============================================================
# ARCHETYPE AFFINITY TESTS
# ============================================================
def test_game_archetype_affinities(game_data):
    embeddings, _, _, archetypes = game_data
    result = calculate_game_archetype_affinities(
        embeddings,
        archetypes,
    )

    assert len(result) == 6
    assert result[
        "dominant_archetype"
    ].tolist() == [
        "Archetype 1",
        "Archetype 2",
        "Archetype 3",
        "Archetype 1",
        "Archetype 2",
        "Archetype 3",
    ]


def test_invalid_archetype_dimensions(game_data):
    embeddings, _, _, _ = game_data
    with pytest.raises(ValueError):

        calculate_game_archetype_affinities(
            embeddings,
            np.eye(4),
        )

# ============================================================
# PROJECTOR METADATA TESTS
# ============================================================
def test_prepare_projector_metadata(
    prepared_metadata,
):

    assert prepared_metadata.shape == (6, 10)
    assert "title" in prepared_metadata.columns
    assert "genres" in prepared_metadata.columns
    assert "dominant_archetype" in (
        prepared_metadata.columns
    )

    assert "archetype_affinity" in (
        prepared_metadata.columns
    )

def test_metadata_without_archetypes(game_data):
    embeddings, item_ids, items, _ = game_data
    result = prepare_projector_metadata(
        item_ids,
        items,
        embeddings,
    )

    assert (
        result["dominant_archetype"] == "Unknown"
    ).all()

def test_custom_metadata_columns(game_data):
    embeddings, item_ids, items, _ = game_data
    result = prepare_projector_metadata(
        item_ids,
        items,
        embeddings,
        columns=("title", "genres"),
    )

    assert result.columns.tolist() == [
        "title",
        "genres",
    ]

# ============================================================
# ARTIFACT LOADING TESTS
# ============================================================
def test_load_projector_artifacts(artifact_dir):
    result = load_projector_artifacts(
        artifact_dir
    )

    assert result["item_factors"].shape == (6, 3)
    assert len(result["item_ids"]) == 6
    assert len(result["items"]) == 6
    assert result["archetypes"].shape == (3, 3)

def test_load_without_archetypes(artifact_dir):
    (
        artifact_dir / "archetypes.npz"
    ).unlink()

    result = load_projector_artifacts(
        artifact_dir
    )

    assert result["archetypes"] is None

# ============================================================
# PROJECTOR GENERATION TESTS
# ============================================================
def test_write_embedding_projector(
    projector_result,
):

    assert projector_result["n_games"] == 6
    assert projector_result["n_dimensions"] == 3
    assert projector_result[
        "config_path"
    ].is_file()

    assert projector_result[
        "tensor_path"
    ].is_file()

    assert projector_result[
        "metadata_path"
    ].is_file()

    assert len(
        projector_result["event_files"]
    ) >= 1

def test_projector_tensor_values(
    projector_result,
    game_data,
):

    embeddings, _, _, _ = game_data
    tensor = np.loadtxt(
        projector_result["tensor_path"],
        delimiter="\t",
    )

    assert np.allclose(
        tensor,
        embeddings,
    )

def test_projector_metadata_values(
    projector_result,
):

    metadata = pd.read_csv(
        projector_result["metadata_path"],
        sep="\t",
    )

    assert len(metadata) == 6
    assert metadata.iloc[0]["title"] == (
        "Action Game"
    )

    assert metadata.iloc[0][
        "dominant_archetype"
    ] == "Archetype 1"

def test_mismatched_projector_metadata(
    game_data,
    prepared_metadata,
    tmp_path,
):

    embeddings, _, _, _ = game_data
    with pytest.raises(ValueError):
        write_embedding_projector(
            embeddings,
            prepared_metadata.iloc[:-1],
            tmp_path / "invalid",
        )

def test_prevent_projector_overwrite(
    game_data,
    prepared_metadata,
    projector_result,
):

    embeddings, _, _, _ = game_data
    output_dir = (
        projector_result["config_path"].parent
    )

    with pytest.raises(FileExistsError):
        write_embedding_projector(
            embeddings,
            prepared_metadata,
            output_dir,
        )

# ============================================================
# OUTPUT VALIDATION TESTS
# ============================================================
def test_validate_projector_outputs(
    projector_result,
):

    output_dir = (
        projector_result["config_path"].parent
    )

    result = validate_projector_outputs(
        output_dir,
        expected_rows=6,
        expected_dimensions=3,
    )

    assert result["n_games"] == 6
    assert result["n_dimensions"] == 3

def test_missing_projector_configuration(
    tmp_path,
):

    with pytest.raises(FileNotFoundError):
        validate_projector_outputs(
            tmp_path
        )

def test_invalid_expected_row_count(
    projector_result,
):

    output_dir = (
        projector_result["config_path"].parent
    )

    with pytest.raises(ValueError):
        validate_projector_outputs(
            output_dir,
            expected_rows=100,
        )

def test_invalid_expected_dimensions(
    projector_result,
):

    output_dir = (
        projector_result["config_path"].parent
    )

    with pytest.raises(ValueError):
        validate_projector_outputs(
            output_dir,
            expected_dimensions=32,
        )

# ============================================================
# COMPLETE INTEGRATION TEST
# ============================================================
def test_generate_game_embedding_projector(
    artifact_dir,
    tmp_path,
):

    result = generate_game_embedding_projector(
        artifact_dir,
        tmp_path / "complete_projector",
    )

    assert result["n_games"] == 6
    assert result["n_dimensions"] == 3
    assert result["config_path"].is_file()
    assert result["metadata_path"].is_file()
    assert result["tensor_path"].is_file()

    assert "dominant_archetype" in (
        result["metadata_columns"]
    )