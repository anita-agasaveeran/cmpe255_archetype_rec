# Tests for shared Part C dataset configuration

from copy import deepcopy
import pytest
import yaml
from archetyperec.evaluation.dataset_config import (
    load_dataset_configuration,
    validate_identifier,
    resolve_project_path,
    resolve_dataset_paths,
    get_model_directory,
    get_result_directory,
    validate_dataset_files,
)
@pytest.fixture
def dataset_config():
    return {
        "evaluation": {
            "k_values": [10, 20, 50],
            "primary_metric": "ndcg@20",
        },
        "paths": {
            "results": "results",
        },
        "datasets": {
            "synthetic": {
                "data_dir": "data/synthetic",
                "artifacts_dir": "artifacts",
                "run_prefix": "synthetic_part_c",
                "results_name": "synthetic",
            },
            "dev": {
                "data_dir": "data/processed_dev",
                "artifacts_dir": "artifacts",
                "run_prefix": None,
                "results_name": "dev",
            },
            "full": {
                "data_dir": "data/processed",
                "artifacts_dir": "artifacts",
                "run_prefix": None,
                "results_name": "full",
            },
        },
    }

@pytest.fixture
def synthetic_paths(dataset_config, tmp_path):
    return resolve_dataset_paths(
        "synthetic",
        config=dataset_config,
        project_root=tmp_path,
    )


def test_load_configuration(
    dataset_config,
    tmp_path,
):

    path = tmp_path / "evaluation.yaml"
    path.write_text(
        yaml.safe_dump(dataset_config)
    )

    assert load_dataset_configuration(path) == dataset_config

def test_missing_configuration(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset_configuration(
            tmp_path / "missing.yaml"
        )

def test_invalid_configuration(tmp_path):
    path = tmp_path / "evaluation.yaml"
    path.write_text("invalid")
    with pytest.raises(ValueError):
        load_dataset_configuration(path)

@pytest.mark.parametrize(
    "section",
    ["evaluation", "paths", "datasets"],
)
def test_missing_configuration_section(
    dataset_config,
    tmp_path,
    section,
):

    del dataset_config[section]
    path = tmp_path / "evaluation.yaml"
    path.write_text(
        yaml.safe_dump(dataset_config)
    )

    with pytest.raises(ValueError):
        load_dataset_configuration(path)

@pytest.mark.parametrize(
    "value",
    ["", "../data", "a/b", "a b", None],
)
def test_invalid_identifier(value):
    with pytest.raises(ValueError):
        validate_identifier(value, "identifier")

def test_relative_project_path(tmp_path):
    result = resolve_project_path(
        "data/synthetic",
        tmp_path,
    )

    assert result == tmp_path / "data/synthetic"

def test_absolute_project_path(tmp_path):
    path = tmp_path / "external_data"
    assert resolve_project_path(
        path,
        tmp_path,
    ) == path

def test_synthetic_dataset_paths(
    synthetic_paths,
    tmp_path,
):

    assert synthetic_paths["dataset"] == "synthetic"
    assert synthetic_paths["data_dir"] == (
        tmp_path / "data/synthetic"
    )

    assert synthetic_paths["run_prefix"] == (
        "synthetic_part_c"
    )

    assert synthetic_paths["evaluation_dir"] == (
        tmp_path
        / "artifacts/synthetic_part_c_evaluation"
    )

    assert synthetic_paths["model_dir"] == (
        tmp_path
        / "artifacts/synthetic_part_c_lightgcn"
    )

@pytest.mark.parametrize(
    "dataset",
    ["dev", "full"],
)
def test_unconfigured_real_dataset(
    dataset_config,
    tmp_path,
    dataset,
):

    with pytest.raises(
        ValueError,
        match="Run prefix is not configured",
    ):
        resolve_dataset_paths(
            dataset,
            config=dataset_config,
            project_root=tmp_path,
        )

@pytest.mark.parametrize(
    "dataset,data_dir",
    [
        ("dev", "data/processed_dev"),
        ("full", "data/processed"),
    ],
)
def test_real_dataset_paths(
    dataset_config,
    tmp_path,
    dataset,
    data_dir,
):

    prefix = f"verified_{dataset}"
    paths = resolve_dataset_paths(
        dataset,
        config=dataset_config,
        project_root=tmp_path,
        run_prefix=prefix,
    )

    assert paths["data_dir"] == tmp_path / data_dir
    assert paths["run_prefix"] == prefix
    assert paths["results_name"] == dataset
    assert paths["model_dir"] == (
        tmp_path
        / "artifacts"
        / f"{prefix}_lightgcn"
    )

def test_unsupported_dataset(
    dataset_config,
    tmp_path,
):

    with pytest.raises(ValueError):
        resolve_dataset_paths(
            "unknown",
            config=dataset_config,
            project_root=tmp_path,
        )

def test_synthetic_artifact_protection(
    dataset_config,
    tmp_path,
):

    with pytest.raises(
        ValueError,
        match="synthetic artifacts",
    ):
        resolve_dataset_paths(
            "dev",
            config=dataset_config,
            project_root=tmp_path,
            run_prefix="synthetic_part_c",
        )

def test_synthetic_data_protection(
    dataset_config,
    tmp_path,
):

    dataset_config["datasets"]["dev"]["data_dir"] = (
        "data/synthetic"
    )

    with pytest.raises(
        ValueError,
        match="overlap synthetic data",
    ):
        resolve_dataset_paths(
            "dev",
            config=dataset_config,
            project_root=tmp_path,
            run_prefix="verified_dev",
        )


def test_results_name_protection(
    dataset_config,
    tmp_path,
):

    dataset_config["datasets"]["dev"]["results_name"] = (
        "synthetic"
    )

    with pytest.raises(
        ValueError,
        match="Results name must match",
    ):
        resolve_dataset_paths(
            "dev",
            config=dataset_config,
            project_root=tmp_path,
            run_prefix="verified_dev",
        )


def test_configuration_not_modified(
    dataset_config,
    tmp_path,
):

    original = deepcopy(dataset_config)
    resolve_dataset_paths(
        "dev",
        config=dataset_config,
        project_root=tmp_path,
        run_prefix="verified_dev",
    )

    assert dataset_config == original

@pytest.mark.parametrize(
    "model",
    ["popularity", "itemknn", "svd", "lightgcn"],
)
def test_model_directory(
    synthetic_paths,
    model,
):

    assert get_model_directory(
        synthetic_paths,
        model,
    ).name == f"synthetic_part_c_{model}"

def test_invalid_model(synthetic_paths):
    with pytest.raises(ValueError):
        get_model_directory(
            synthetic_paths,
            "unknown",
        )

def test_result_directory(synthetic_paths):
    result = get_result_directory(
        synthetic_paths,
        "training",
    )

    assert result == (
        synthetic_paths["results"]
        / "training/synthetic"
    )

def test_cross_model_result_directory(
    synthetic_paths,
):

    result = get_result_directory(
        synthetic_paths,
        "failure_cases",
        cross_model=True,
    )

    assert result == (
        synthetic_paths["results"]
        / "failure_cases/synthetic_cross_model"
    )

def test_invalid_result_category(
    synthetic_paths,
):

    with pytest.raises(ValueError):
        get_result_directory(
            synthetic_paths,
            "../outside",
        )

def test_missing_dataset_files(
    synthetic_paths,
):

    with pytest.raises(FileNotFoundError):
        validate_dataset_files(synthetic_paths)

def create_required_files(paths):
    files = [
        paths["interactions_path"],
        paths["items_path"],
        paths["comparison_path"],
    ]

    for model, directory in paths["model_dirs"].items():
        files.append(
            directory / "metrics.json"
        )

        if model in ("svd", "lightgcn"):
            files.extend([
                directory / "embeddings.npz",
                directory / "ids.npz",
            ])

    files.extend([
        paths["model_dir"] / "config.yaml",
        paths["model_dir"] / "archetypes.npz",
        paths["model_dir"] / "archetypes.json",
        paths["model_dir"] / "items.parquet",
    ])

    for path in files:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text("test data")

    return files

def test_valid_dataset_files(
    synthetic_paths,
):

    expected = create_required_files(
        synthetic_paths
    )

    actual = validate_dataset_files(
        synthetic_paths
    )

    assert set(actual) == set(expected)

def test_empty_dataset_file(
    synthetic_paths,
):

    create_required_files(synthetic_paths)
    synthetic_paths["items_path"].write_text("")
    with pytest.raises(
        ValueError,
        match="Empty required dataset files",
    ):
        validate_dataset_files(synthetic_paths)

def test_dataset_output_isolation(
    dataset_config,
    tmp_path,
):

    resolved = []
    for dataset in ("synthetic", "dev", "full"):
        prefix = (
            None
            if dataset == "synthetic"
            else f"verified_{dataset}"
        )

        resolved.append(
            resolve_dataset_paths(
                dataset,
                config=dataset_config,
                project_root=tmp_path,
                run_prefix=prefix,
            )
        )

    evaluation_dirs = {
        paths["evaluation_dir"]
        for paths in resolved
    }

    result_dirs = {
        get_result_directory(
            paths,
            "model_comparison",
        )
        for paths in resolved
    }

    assert len(evaluation_dirs) == 3
    assert len(result_dirs) == 3

# ============================================================
# SHARED COMMAND-LINE VALIDATION
# ============================================================
def test_cli_default_dataset(monkeypatch, synthetic_paths):
    from archetyperec.evaluation import dataset_config as module
    monkeypatch.setattr(
        module,
        "load_dataset_configuration",
        lambda path: {},
    )

    monkeypatch.setattr(
        module,
        "resolve_dataset_paths",
        lambda **kwargs: synthetic_paths,
    )

    monkeypatch.setattr(
        module,
        "validate_dataset_files",
        lambda paths: [],
    )

    args, config, paths = (
        module.parse_dataset_arguments(argv=[])
    )

    assert args.dataset == "synthetic"
    assert args.run_prefix is None
    assert paths == synthetic_paths

@pytest.mark.parametrize(
    "dataset",
    ["dev", "full"],
)
def test_cli_real_dataset_selection(
    monkeypatch,
    synthetic_paths,
    dataset,
):

    from archetyperec.evaluation import dataset_config as module
    captured = {}
    def fake_resolver(**kwargs):
        captured.update(kwargs)
        return synthetic_paths

    monkeypatch.setattr(
        module,
        "load_dataset_configuration",
        lambda path: {},
    )

    monkeypatch.setattr(
        module,
        "resolve_dataset_paths",
        fake_resolver,
    )

    monkeypatch.setattr(
        module,
        "validate_dataset_files",
        lambda paths: [],
    )

    args, config, paths = (
        module.parse_dataset_arguments(
            argv=[
                "--dataset",
                dataset,
                "--run-prefix",
                "verified_run",
            ]
        )
    )

    assert args.dataset == dataset
    assert captured["dataset"] == dataset
    assert captured["run_prefix"] == "verified_run"

def test_cli_invalid_dataset():
    from archetyperec.evaluation.dataset_config import (
        parse_dataset_arguments,
    )

    with pytest.raises(SystemExit) as error:
        parse_dataset_arguments(
            argv=["--dataset", "unknown"]
        )

    assert error.value.code == 2

def test_cli_unknown_argument():
    from archetyperec.evaluation.dataset_config import (
        parse_dataset_arguments,
    )

    with pytest.raises(SystemExit) as error:
        parse_dataset_arguments(
            argv=["--invalid-argument"]
        )

    assert error.value.code == 2

def test_cli_missing_real_run_prefix(
    dataset_config,
    tmp_path,
):

    from archetyperec.evaluation.dataset_config import (
        parse_dataset_arguments,
    )

    path = tmp_path / "evaluation.yaml"
    path.write_text(
        yaml.safe_dump(dataset_config)
    )

    with pytest.raises(
        ValueError,
        match="Run prefix is not configured",
    ):

        parse_dataset_arguments(
            argv=[
                "--dataset",
                "dev",
                "--config",
                str(path),
            ]
        )