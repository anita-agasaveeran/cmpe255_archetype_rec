# TensorBoard embedding projector for game visualization.

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from torch.utils.tensorboard import SummaryWriter
from tensorboard.plugins import projector
from google.protobuf import text_format
from archetyperec.evaluation.archetype_analysis import (
    calculate_archetype_item_scores,
)

DEFAULT_METADATA_COLUMNS = (
    "title",
    "item_id",
    "genres",
    "tags",
    "developer",
    "publisher",
    "price",
    "release_date",
    "dominant_archetype",
    "archetype_affinity",
)

# ============================================================
# EMBEDDING VALIDATION
# ============================================================
def validate_game_embeddings(
    embeddings,
    item_ids,
):
    # Validate game embeddings and their corresponding IDs.
    matrix = np.asarray(
        embeddings,
        dtype=float,
    )

    ids = np.asarray(item_ids)

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
    ):
        raise ValueError(
            "Game embeddings must be a nonempty 2D matrix."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Game embeddings contain non-finite values."
        )

    if ids.ndim != 1:
        raise ValueError(
            "Game IDs must be one-dimensional."
        )

    if len(ids) != len(matrix):
        raise ValueError(
            "Game IDs must match embedding rows."
        )

    if pd.isna(ids).any():
        raise ValueError(
            "Game IDs cannot contain missing values."
        )

    ids = ids.astype(str)

    if any(not value.strip() for value in ids):
        raise ValueError(
            "Game IDs cannot be empty."
        )

    if len(set(ids)) != len(ids):
        raise ValueError(
            "Game IDs must be unique."
        )

    return matrix, ids

# ============================================================
# METADATA FORMATTING
# ============================================================
def format_metadata_value(value):
    # Convert metadata into a safe TensorBoard text value.
    if isinstance(
        value,
        (list, tuple, np.ndarray),
    ):
        result = ", ".join(
            format_metadata_value(item)
            for item in value
        )

    elif value is None or pd.isna(value):
        result = "Unknown"

    else:
        result = str(value)

    result = (
        result
        .replace("\t", " ")
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )

    return result or "Unknown"

def align_game_metadata(
    item_ids,
    items,
):
    # Align metadata rows with the game embedding order.
    if "item_id" not in items.columns:
        raise ValueError(
            "Metadata must contain item_id."
        )

    frame = items.copy()
    if frame["item_id"].isna().any():
        raise ValueError(
            "Metadata contains missing game IDs."
        )

    frame["item_id"] = (
        frame["item_id"].astype(str)
    )

    if frame["item_id"].duplicated().any():
        raise ValueError(
            "Metadata contains duplicate game IDs."
        )

    ids = np.asarray(item_ids).astype(str)
    missing = set(ids) - set(frame["item_id"])
    if missing:
        raise ValueError(
            "Metadata is missing game IDs: "
            f"{sorted(missing)[:5]}"
        )

    aligned = (
        frame
        .set_index("item_id")
        .loc[ids]
        .reset_index()
    )

    return aligned

# ============================================================
# GAME ARCHETYPE AFFINITIES
# ============================================================
def calculate_game_archetype_affinities(
    item_factors,
    archetypes,
):
    # Identify each game's strongest archetype affinity.
    matrix = np.asarray(
        item_factors,
        dtype=float,
    )

    archetypes = np.asarray(
        archetypes,
        dtype=float,
    )

    if (
        matrix.ndim != 2
        or archetypes.ndim != 2
        or len(matrix) == 0
        or len(archetypes) == 0
        or matrix.shape[1] != archetypes.shape[1]
    ):
        raise ValueError(
            "Invalid game or archetype dimensions."
        )

    if (
        not np.isfinite(matrix).all()
        or not np.isfinite(archetypes).all()
    ):
        raise ValueError(
            "Game or archetype embeddings contain "
            "non-finite values."
        )

    scores = calculate_archetype_item_scores(
        archetypes,
        matrix,
    )

    dominant = np.argmax(
        scores,
        axis=0,
    )

    strongest = np.max(
        scores,
        axis=0,
    )

    return pd.DataFrame({
        "dominant_archetype": [
            f"Archetype {index + 1}"
            for index in dominant
        ],
        "archetype_affinity": strongest,
    })

# ============================================================
# PREPARE PROJECTOR METADATA
# ============================================================
def prepare_projector_metadata(
    item_ids,
    items,
    item_factors,
    archetypes=None,
    columns=DEFAULT_METADATA_COLUMNS,
):
    # Prepare ordered metadata for TensorBoard.
    matrix, ids = validate_game_embeddings(
        item_factors,
        item_ids,
    )

    frame = align_game_metadata(
        ids,
        items,
    )

    if archetypes is not None:
        affinities = (
            calculate_game_archetype_affinities(
                matrix,
                archetypes,
            )
        )

        frame["dominant_archetype"] = (
            affinities["dominant_archetype"]
        )

        frame["archetype_affinity"] = (
            affinities["archetype_affinity"]
        )

    columns = tuple(columns)
    if not columns:
        raise ValueError(
            "At least one metadata column is required."
        )

    if len(set(columns)) != len(columns):
        raise ValueError(
            "Metadata columns must be unique."
        )

    for column in columns:
        if column not in frame.columns:
            frame[column] = "Unknown"

    frame = frame.loc[:, list(columns)].copy()
    for column in frame.columns:
        if column == "archetype_affinity":
            frame[column] = frame[column].map(
                lambda value: (
                    f"{float(value):.6f}"
                    if isinstance(
                        value,
                        (int, float, np.number),
                    )
                    else format_metadata_value(value)
                )
            )

        else:
            frame[column] = frame[column].map(
                format_metadata_value
            )

    return frame

# ============================================================
# LOAD EXISTING MODEL ARTIFACTS
# ============================================================
def load_projector_artifacts(run_dir):
    # Load game embeddings, IDs, metadata, and archetypes.
    run_dir = Path(run_dir)
    with np.load(
        run_dir / "embeddings.npz",
        allow_pickle=False,
    ) as data:

        item_factors = data["item_factors"]

    with np.load(
        run_dir / "ids.npz",
        allow_pickle=False,
    ) as data:

        item_ids = data["item_ids"]

    items = pd.read_parquet(
        run_dir / "items.parquet"
    )

    archetypes = None
    archetype_path = (
        run_dir / "archetypes.npz"
    )

    if archetype_path.is_file():
        with np.load(
            archetype_path,
            allow_pickle=False,
        ) as data:

            archetypes = data["A"]

    item_factors, item_ids = (
        validate_game_embeddings(
            item_factors,
            item_ids,
        )
    )

    return {
        "item_factors": item_factors,
        "item_ids": item_ids,
        "items": items,
        "archetypes": archetypes,
    }

# ============================================================
# CREATE TENSORBOARD PROJECTOR
# ============================================================
def write_embedding_projector(
    embeddings,
    metadata,
    output_dir,
    tag="game_embeddings",
):
    # Write game embeddings and metadata to TensorBoard.
    matrix = np.asarray(
        embeddings,
        dtype=float,
    )

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(
            "Invalid embedding matrix."
        )

    if not isinstance(metadata, pd.DataFrame):
        raise ValueError(
            "Metadata must be a DataFrame."
        )

    if len(metadata) != len(matrix):
        raise ValueError(
            "Metadata must match embedding rows."
        )

    if len(metadata.columns) == 0:
        raise ValueError(
            "Metadata must contain at least one column."
        )

    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(
            "Embedding tag cannot be empty."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config_path = (
        output_dir / "projector_config.pbtxt"
    )

    if config_path.exists():
        raise FileExistsError(
            "A projector already exists in this directory. "
            "Use a new output directory."
        )

    tensor = torch.tensor(
        matrix,
        dtype=torch.float32,
    )

    if not torch.isfinite(tensor).all():
        raise ValueError(
            "Embeddings exceed float32 numerical limits."
        )

    header = [
        format_metadata_value(column)
        for column in metadata.columns
    ]

    rows = [
        [
            format_metadata_value(value)
            for value in row
        ]
        for row in metadata.itertuples(
            index=False,
            name=None,
        )
    ]

    writer = SummaryWriter(
        log_dir=str(output_dir)
    )

    try:
        writer.add_embedding(
            tensor,
            metadata=rows,
            metadata_header=header,
            global_step=0,
            tag=tag,
        )

        writer.flush()

    finally:
        writer.close()

    return validate_projector_outputs(
        output_dir,
        expected_rows=len(matrix),
        expected_dimensions=matrix.shape[1],
    )

# ============================================================
# OUTPUT VALIDATION
# ============================================================
def validate_projector_outputs(
    output_dir,
    expected_rows=None,
    expected_dimensions=None,
):
    # Verify projector configuration and generated files.
    output_dir = Path(output_dir)
    config_path = (
        output_dir / "projector_config.pbtxt"
    )

    if not config_path.is_file():
        raise FileNotFoundError(
            "Projector configuration was not generated."
        )

    config = projector.ProjectorConfig()

    text_format.Parse(
        config_path.read_text(encoding="utf-8"),
        config,
    )

    if len(config.embeddings) != 1:
        raise ValueError(
            "Expected exactly one projector embedding."
        )

    entry = config.embeddings[0]

    if not entry.tensor_path or not entry.metadata_path:
        raise ValueError(
            "Projector configuration is incomplete."
        )

    tensor_path = (
        output_dir / entry.tensor_path
    )

    metadata_path = (
        output_dir / entry.metadata_path
    )

    for path in (tensor_path, metadata_path):

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing projector file: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Empty projector file: {path}"
            )

    tensor = np.loadtxt(
        tensor_path,
        delimiter="\t",
        ndmin=2,
    )

    metadata = pd.read_csv(
        metadata_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        quoting=3,
    )

    if not np.isfinite(tensor).all():
        raise ValueError(
            "Projector tensor contains non-finite values."
        )

    if len(tensor) != len(metadata):
        raise ValueError(
            "Projector tensor and metadata rows do not match."
        )

    if (
        expected_rows is not None
        and len(tensor) != expected_rows
    ):
        raise ValueError(
            "Unexpected projector row count."
        )

    if (
        expected_dimensions is not None
        and tensor.shape[1] != expected_dimensions
    ):
        raise ValueError(
            "Unexpected projector embedding dimensions."
        )

    event_files = sorted(
        output_dir.rglob(
            "events.out.tfevents*"
        )
    )

    if not event_files:
        raise FileNotFoundError(
            "No TensorBoard event files generated."
        )

    return {
        "config_path": config_path,
        "tensor_path": tensor_path,
        "metadata_path": metadata_path,
        "event_files": event_files,
        "n_games": len(tensor),
        "n_dimensions": tensor.shape[1],
        "metadata_columns": (
            metadata.columns.tolist()
        ),
    }

# ============================================================
# COMPLETE PROJECTOR GENERATION
# ============================================================
def generate_game_embedding_projector(
    run_dir,
    output_dir,
    tag="game_embeddings",
):
    # Generate a complete game embedding projector.
    artifacts = load_projector_artifacts(
        run_dir
    )

    metadata = prepare_projector_metadata(
        item_ids=artifacts["item_ids"],
        items=artifacts["items"],
        item_factors=artifacts["item_factors"],
        archetypes=artifacts["archetypes"],
    )

    return write_embedding_projector(
        embeddings=artifacts["item_factors"],
        metadata=metadata,
        output_dir=output_dir,
        tag=tag,
    )