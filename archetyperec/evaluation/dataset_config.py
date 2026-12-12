# Shared dataset configuration for Part C evaluation

import re
from pathlib import Path
import yaml
import argparse

SUPPORTED_DATASETS = (
    "synthetic",
    "dev",
    "full",
)

SUPPORTED_MODELS = (
    "popularity",
    "itemknn",
    "svd",
    "lightgcn",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = (
    PROJECT_ROOT / "configs/evaluation.yaml"
)

# Load the evaluation configuration.
def load_dataset_configuration(config_path=None):
    path = (
        Path(config_path)
        if config_path is not None
        else CONFIG_PATH
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Evaluation configuration must be a mapping."
        )

    for section in ("evaluation", "paths", "datasets"):
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    return config

# Validate a dataset or run identifier.
def validate_identifier(value, name):
    if not isinstance(value, str):
        raise ValueError(
            f"{name} must be a non-empty string."
        )

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        value,
    ):
        raise ValueError(
            f"Invalid {name}: {value}"
        )

    return value

# Resolve paths relative to the project root.
def resolve_project_path(value, project_root):
    if not isinstance(value, (str, Path)):
        raise ValueError(
            "Path must be a string or Path."
        )

    if not str(value).strip():
        raise ValueError(
            "Path cannot be empty."
        )

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(project_root) / path

    return path.resolve()

# Resolve dataset-specific input and output paths.
def resolve_dataset_paths(
    dataset,
    config=None,
    project_root=None,
    run_prefix=None,
):

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset}"
        )

    if config is None:
        config = load_dataset_configuration()

    root = (
        Path(project_root).resolve()
        if project_root is not None
        else PROJECT_ROOT
    )

    datasets = config.get("datasets", {})
    settings = datasets.get(dataset)
    if not isinstance(settings, dict):
        raise ValueError(
            f"Missing dataset configuration: {dataset}"
        )

    required_fields = (
        "data_dir",
        "artifacts_dir",
        "run_prefix",
        "results_name",
    )

    for field in required_fields:
        if field not in settings:
            raise ValueError(
                f"Missing dataset setting: {field}"
            )

    prefix = (
        run_prefix
        if run_prefix is not None
        else settings["run_prefix"]
    )

    if prefix is None:
        raise ValueError(
            f"Run prefix is not configured for '{dataset}'. "
            "Supply the verified model run prefix."
        )

    prefix = validate_identifier(
        prefix,
        "run prefix",
    )

    results_name = validate_identifier(
        settings["results_name"],
        "results name",
    )

    if results_name != dataset:
        raise ValueError(
            "Results name must match the dataset."
        )

    data_dir = resolve_project_path(
        settings["data_dir"],
        root,
    )

    artifacts = resolve_project_path(
        settings["artifacts_dir"],
        root,
    )

    results = resolve_project_path(
        config["paths"]["results"],
        root,
    )

    # Prevent real-data runs from using synthetic inputs.
    if dataset != "synthetic":
        synthetic = datasets.get("synthetic", {})
        synthetic_data = resolve_project_path(
            synthetic["data_dir"],
            root,
        )

        synthetic_prefix = synthetic["run_prefix"]
        if (
            data_dir == synthetic_data
            or synthetic_data in data_dir.parents
            or data_dir in synthetic_data.parents
        ):
            raise ValueError(
                "Real-data paths overlap synthetic data."
            )

        if (
            prefix == synthetic_prefix
            or prefix.lower().startswith("synthetic")
        ):
            raise ValueError(
                "Real-data runs cannot use synthetic artifacts."
            )

    model_dirs = {
        model: artifacts / f"{prefix}_{model}"
        for model in SUPPORTED_MODELS
    }

    return {
        "dataset": dataset,
        "project_root": root,
        "run_prefix": prefix,
        "results_name": results_name,
        "data_dir": data_dir,
        "artifacts": artifacts,
        "results": results,
        "evaluation_dir": (
            artifacts / f"{prefix}_evaluation"
        ),
        "model_dirs": model_dirs,
        "model_dir": model_dirs["lightgcn"],
        "comparison_path": (
            artifacts / f"{prefix}_comparison.csv"
        ),
        "sweep_dir": (
            model_dirs["lightgcn"] / "archetype_sweep"
        ),
        "interactions_path": (
            data_dir / "interactions.parquet"
        ),
        "items_path": (
            data_dir / "items.parquet"
        ),
    }

# Resolve a model-specific artifact directory.
def get_model_directory(paths, model):
    if model not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model}"
        )

    return paths["model_dirs"][model]

# Resolve a dataset-specific results directory.
def get_result_directory(
    paths,
    category,
    cross_model=False,
):

    category = validate_identifier(
        category,
        "results category",
    )

    name = paths["results_name"]
    if cross_model:
        name = f"{name}_cross_model"

    return (
        paths["results"]
        / category
        / name
    )

# Validate required dataset and model input files.
def validate_dataset_files(paths):
    required = [
        paths["interactions_path"],
        paths["items_path"],
        paths["comparison_path"],
    ]

    for model in SUPPORTED_MODELS:
        model_dir = get_model_directory(
            paths,
            model,
        )

        required.append(
            model_dir / "metrics.json"
        )

        if model in ("svd", "lightgcn"):
            required.extend([
                model_dir / "embeddings.npz",
                model_dir / "ids.npz",
            ])

    required.extend([
        paths["model_dir"] / "config.yaml",
        paths["model_dir"] / "archetypes.npz",
        paths["model_dir"] / "archetypes.json",
        paths["model_dir"] / "items.parquet",
    ])

    missing = [
        path
        for path in required
        if not path.is_file()
    ]

    if missing:
        details = "\n".join(
            str(path) for path in missing
        )

        raise FileNotFoundError(
            f"Missing required dataset files:\n{details}"
        )

    empty = [
        path
        for path in required
        if path.stat().st_size == 0
    ]

    if empty:
        details = "\n".join(
            str(path) for path in empty
        )

        raise ValueError(
            f"Empty required dataset files:\n{details}"
        )

    return required

# Parse shared dataset arguments for evaluation scripts.
def parse_dataset_arguments(description=None, argv=None):
    parser = argparse.ArgumentParser(
        description=description
    )

    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="synthetic",
        help="Dataset to evaluate.",
    )

    parser.add_argument(
        "--run-prefix",
        default=None,
        help="Verified model artifact run prefix.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Evaluation configuration file.",
    )

    args = parser.parse_args(argv)
    config = load_dataset_configuration(
        args.config
    )

    paths = resolve_dataset_paths(
        dataset=args.dataset,
        config=config,
        run_prefix=args.run_prefix,
    )

    validate_dataset_files(paths)

    return args, config, paths