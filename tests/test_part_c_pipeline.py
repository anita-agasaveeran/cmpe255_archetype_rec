# Automated tests for the Part C central evaluation pipeline

import json
import subprocess
import sys
import pandas as pd
import pytest
import yaml

from scripts import generate_part_c_results as pipeline

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def evaluation_config():
    return {
        "evaluation": {
            "models": [
                "popularity",
                "itemknn",
                "svd",
                "lightgcn",
            ],
            "k_values": [10, 20, 50],
            "primary_metric": "ndcg@20",
            "archetypes": {
                "k_values": [4, 5, 6, 7, 8],
            },
        },
        "visualization": {
            "dpi": 300,
        },
        "paths": {
            "artifacts": "artifacts",
            "results": "results",
            "training": "results/training",
            "model_comparison": "results/model_comparison",
            "statistical_tests": "results/statistical_tests",
            "user_segments": "results/user_segments",
            "beyond_accuracy": "results/beyond_accuracy",
            "tuning": "results/tuning",
            "ablations": "results/ablations",
            "archetypes": "results/archetypes",
            "clustering": "results/clustering",
            "dimensionality_reduction": (
                "results/dimensionality_reduction"
            ),
            "tensorboard": "results/tensorboard",
            "failure_cases": "results/failure_cases",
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
def temporary_project(
    tmp_path,
    monkeypatch,
    evaluation_config,
):

    config_path = (
        tmp_path / "configs/evaluation.yaml"
    )

    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(evaluation_config)
    )

    monkeypatch.setattr(
        pipeline,
        "PROJECT_ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        pipeline,
        "CONFIG_PATH",
        config_path,
    )

    monkeypatch.setattr(
        pipeline,
        "SCRIPTS_DIR",
        tmp_path / "scripts",
    )

    return tmp_path

@pytest.fixture
def dataset_paths(
    temporary_project,
    evaluation_config,
):

    return pipeline.resolve_dataset_paths(
        "synthetic",
        evaluation_config,
    )

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def create_file(path, content="test data"):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(content)

    return path

def create_required_inputs(paths):
    create_file(
        paths["data_dir"] / "interactions.parquet"
    )

    create_file(
        paths["data_dir"] / "items.parquet"
    )

    create_file(paths["comparison_path"])

    for model in pipeline.MODELS:
        run_dir = (
            paths["artifacts"]
            / f"{paths['run_prefix']}_{model}"
        )

        create_file(run_dir / "metrics.json")

        if model in ("svd", "lightgcn"):
            create_file(run_dir / "embeddings.npz")
            create_file(run_dir / "ids.npz")
            config = {
                "eval": {
                    "ks": [10, 20, 50],
                },
                "data": {
                    "processed_dir": "data/synthetic",
                },
            }

            create_file(
                run_dir / "config.yaml",
                yaml.safe_dump(config),
            )

    for filename in [
        "archetypes.npz",
        "archetypes.json",
        "items.parquet",
        "seen.npz",
    ]:

        create_file(
            paths["model_dir"] / filename
        )

def create_existing_evaluation(
    paths,
    n_records=48,
    passed=True,
):

    directory = paths["evaluation_dir"]
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    create_file(
        directory / "per_user_metrics.parquet"
    )

    create_file(
        directory / "recommendations.parquet"
    )

    create_file(
        directory / "model_comparison.csv"
    )

    pd.DataFrame({
        "passed": [passed] * n_records,
    }).to_csv(
        directory / "metric_verification.csv",
        index=False,
    )

def create_existing_sweep(
    paths,
    ks=(4, 5, 6, 7, 8),
):

    directory = (
        paths["model_dir"] / "archetype_sweep"
    )

    create_file(directory / "summary.csv")

    for k in ks:
        create_file(directory / f"k{k}.npz")
        create_file(directory / f"k{k}.json")

# ============================================================
# COMMAND-LINE ARGUMENT TESTS
# ============================================================
def test_default_dataset(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_part_c_results.py"],
    )

    args = pipeline.parse_arguments()

    assert args.dataset == "synthetic"

@pytest.mark.parametrize(
    "dataset",
    ["synthetic", "dev", "full"],
)
def test_supported_dataset_arguments(
    monkeypatch,
    dataset,
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--dataset",
            dataset,
        ],
    )

    args = pipeline.parse_arguments()

    assert args.dataset == dataset

def test_invalid_dataset_argument(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--dataset",
            "unknown",
        ],
    )

    with pytest.raises(SystemExit) as error:
        pipeline.parse_arguments()

    assert error.value.code == 2

def test_pipeline_flags(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--skip-model-evaluation",
            "--skip-archetype-sweep",
            "--validate-only",
        ],
    )

    args = pipeline.parse_arguments()
    assert args.skip_model_evaluation
    assert args.skip_archetype_sweep
    assert args.validate_only

# ============================================================
# CONFIGURATION TESTS
# ============================================================
def test_load_valid_configuration(
    temporary_project,
    evaluation_config,
):

    config = pipeline.load_configuration()
    assert config == evaluation_config

def test_missing_configuration_file(
    temporary_project,
):

    pipeline.CONFIG_PATH.unlink()
    with pytest.raises(FileNotFoundError):
        pipeline.load_configuration()

@pytest.mark.parametrize(
    "section",
    [
        "evaluation",
        "visualization",
        "paths",
    ],
)
def test_missing_configuration_section(
    temporary_project,
    evaluation_config,
    section,
):
    evaluation_config.pop(section)
    pipeline.CONFIG_PATH.write_text(
        yaml.safe_dump(evaluation_config)
    )

    with pytest.raises(
        ValueError,
        match="Missing configuration section",
    ):
        pipeline.load_configuration()

    with pytest.raises(
        ValueError,
        match="Missing configuration section",
    ):

        pipeline.load_configuration()

def test_missing_configuration_path(
    temporary_project,
    evaluation_config,
):

    evaluation_config["paths"].pop(
        "failure_cases"
    )

    pipeline.CONFIG_PATH.write_text(
        yaml.safe_dump(evaluation_config)
    )

    with pytest.raises(
        ValueError,
        match="Missing configuration paths",
    ):

        pipeline.load_configuration()

# ============================================================
# DATASET PROTECTION TESTS
# ============================================================
def test_resolve_synthetic_paths(
    dataset_paths,
    temporary_project,
):

    assert dataset_paths["dataset"] == "synthetic"
    assert (
        dataset_paths["run_prefix"]
        == "synthetic_part_c"
    )

    assert dataset_paths["data_dir"] == (
        temporary_project / "data/synthetic"
    )

    assert dataset_paths["model_dir"] == (
        temporary_project
        / "artifacts/synthetic_part_c_lightgcn"
    )

@pytest.mark.parametrize(
    "dataset",
    ["dev", "unknown"],
)
def test_unintegrated_dataset_rejected(
    temporary_project,
    evaluation_config,
    dataset,
):

    with pytest.raises(
        ValueError,
        match="not integrated yet",
    ):

        pipeline.resolve_dataset_paths(
            dataset,
            evaluation_config,
        )

def test_full_dataset_needs_run_prefix(
    temporary_project,
    evaluation_config,
):

    with pytest.raises(
        ValueError,
        match="Run prefix is not configured",
    ):

        pipeline.resolve_dataset_paths(
            "full",
            evaluation_config,
        )

# ============================================================
# REQUIRED INPUT VALIDATION TESTS
# ============================================================
def test_valid_required_inputs(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    pipeline.validate_inputs(
        dataset_paths,
        evaluation_config,
    )


def test_missing_required_input(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    (
        dataset_paths["model_dir"]
        / "embeddings.npz"
    ).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Missing or empty input files",
    ):

        pipeline.validate_inputs(
            dataset_paths,
            evaluation_config,
        )

def test_empty_required_input(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    (
        dataset_paths["model_dir"]
        / "embeddings.npz"
    ).write_text("")

    with pytest.raises(FileNotFoundError):
        pipeline.validate_inputs(
            dataset_paths,
            evaluation_config,
        )

def test_incompatible_k_values(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    evaluation_config["evaluation"][
        "k_values"
    ] = [5, 10, 20]

    with pytest.raises(
        ValueError,
        match="Evaluation K values",
    ):

        pipeline.validate_inputs(
            dataset_paths,
            evaluation_config,
        )

def test_incompatible_dataset(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    config_path = (
        dataset_paths["model_dir"]
        / "config.yaml"
    )

    config = yaml.safe_load(
        config_path.read_text()
    )

    config["data"]["processed_dir"] = "data/dev"
    config_path.write_text(
        yaml.safe_dump(config)
    )

    with pytest.raises(
        ValueError,
        match="different dataset",
    ):

        pipeline.validate_inputs(
            dataset_paths,
            evaluation_config,
        )

def test_incompatible_models(
    dataset_paths,
    evaluation_config,
):

    create_required_inputs(dataset_paths)
    evaluation_config["evaluation"][
        "models"
    ] = ["lightgcn"]

    with pytest.raises(
        ValueError,
        match="Configured models",
    ):

        pipeline.validate_inputs(
            dataset_paths,
            evaluation_config,
        )

# ============================================================
# EXISTING EVALUATION REUSE TESTS
# ============================================================
def test_valid_existing_evaluation(
    dataset_paths,
):

    create_existing_evaluation(dataset_paths)
    pipeline.validate_existing_evaluation(
        dataset_paths
    )

def test_missing_existing_evaluation(
    dataset_paths,
):

    with pytest.raises(FileNotFoundError):
        pipeline.validate_existing_evaluation(
            dataset_paths
        )

def test_empty_existing_evaluation(
    dataset_paths,
):

    create_existing_evaluation(dataset_paths)
    (
        dataset_paths["evaluation_dir"]
        / "recommendations.parquet"
    ).write_text("")

    with pytest.raises(FileNotFoundError):
        pipeline.validate_existing_evaluation(
            dataset_paths
        )

def test_incomplete_metric_verification(
    dataset_paths,
):

    create_existing_evaluation(
        dataset_paths,
        n_records=47,
    )

    with pytest.raises(
        ValueError,
        match="Expected 48",
    ):

        pipeline.validate_existing_evaluation(
            dataset_paths
        )

def test_failed_metric_verification(
    dataset_paths,
):

    create_existing_evaluation(
        dataset_paths,
        passed=False,
    )

    with pytest.raises(
        ValueError,
        match="did not pass",
    ):

        pipeline.validate_existing_evaluation(
            dataset_paths
        )

# ============================================================
# ARCHETYPE SWEEP REUSE TESTS
# ============================================================
def test_valid_existing_sweep(
    dataset_paths,
    evaluation_config,
):

    create_existing_sweep(dataset_paths)
    pipeline.validate_existing_sweep(
        dataset_paths,
        evaluation_config,
    )

def test_missing_sweep_configuration(
    dataset_paths,
    evaluation_config,
):

    create_existing_sweep(
        dataset_paths,
        ks=(4, 5, 6, 7),
    )

    with pytest.raises(FileNotFoundError):
        pipeline.validate_existing_sweep(
            dataset_paths,
            evaluation_config,
        )

def test_empty_sweep_artifact(
    dataset_paths,
    evaluation_config,
):

    create_existing_sweep(dataset_paths)
    (
        dataset_paths["model_dir"]
        / "archetype_sweep/k4.npz"
    ).write_text("")

    with pytest.raises(FileNotFoundError):
        pipeline.validate_existing_sweep(
            dataset_paths,
            evaluation_config,
        )

# ============================================================
# SCRIPT EXECUTION TESTS
# ============================================================
def test_successful_script_execution(
    temporary_project,
    monkeypatch,
):

    script_path = create_file(
        pipeline.SCRIPTS_DIR / "example.py",
        "print('success')",
    )

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command,
            returncode=0,
        )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        fake_run,
    )

    result = pipeline.run_script(
        "Example analysis",
        "example.py",
    )

    assert result["status"] == "completed"
    assert result["stage"] == "Example analysis"
    assert result["seconds"] >= 0
    assert calls[0][0] == [
        sys.executable,
        "-u",
        str(script_path),
    ]

    assert calls[0][1]["check"] is True
    assert (
        calls[0][1]["cwd"]
        == temporary_project
    )

def test_missing_script(
    temporary_project,
):

    with pytest.raises(FileNotFoundError):
        pipeline.run_script(
            "Missing analysis",
            "missing.py",
        )

def test_failed_script_execution(
    temporary_project,
    monkeypatch,
):

    create_file(
        pipeline.SCRIPTS_DIR / "example.py"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(
            1,
            command,
        )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        subprocess.CalledProcessError
    ):

        pipeline.run_script(
            "Failed analysis",
            "example.py",
        )

# ============================================================
# RESULT INVENTORY TESTS
# ============================================================
def test_result_inventory(dataset_paths):
    directory = dataset_paths["results"]

    create_file(
        directory / "training/synthetic/loss.png"
    )

    create_file(
        directory / "model_comparison/synthetic/ndcg.png"
    )

    create_file(
        directory / "statistical_tests/synthetic/results.csv"
    )

    # Results from other datasets must not be counted.
    create_file(
        directory / "training/dev/loss.png"
    )

    create_file(
        directory / "training/full/loss.png"
    )

    inventory = pipeline.summarize_results(
        dataset_paths
    )

    assert inventory["png_files"] == 2
    assert inventory["csv_files"] == 1
    assert inventory["empty_files"] == 0

def test_empty_result_file(dataset_paths):
    create_file(
        dataset_paths["results"]
        / "training/synthetic/empty.png",
        "",
    )

    with pytest.raises(
        ValueError,
        match="Empty result files",
    ):
        pipeline.summarize_results(
            dataset_paths
        )

# ============================================================
# EXECUTION SUMMARY TESTS
# ============================================================
def test_save_execution_summary(dataset_paths):
    stages = [
        {
            "stage": "Model evaluation",
            "status": "reused",
            "seconds": 0,
        },
        {
            "stage": "Embedding analysis",
            "status": "completed",
            "seconds": 2.5,
        },
        {
            "stage": "Tuning and ablation analysis",
            "status": "pending",
            "seconds": 0,
        },
    ]

    inventory = {
        "png_files": 63,
        "csv_files": 37,
        "empty_files": 0,
    }

    output_path = pipeline.save_execution_summary(
        dataset_paths,
        stages,
        2.5,
        inventory,
    )

    assert output_path.is_file()

    summary = json.loads(
        output_path.read_text()
    )

    assert summary["dataset"] == "synthetic"
    assert summary["pipeline_status"] == "partial"
    assert summary["stages"] == stages
    assert summary["inventory"] == inventory
    assert summary["total_seconds"] == 2.5

# ============================================================
# CENTRAL PIPELINE INTEGRATION TESTS
# ============================================================
def test_validate_only_pipeline(
    dataset_paths,
    evaluation_config,
    monkeypatch,
):

    create_required_inputs(dataset_paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--dataset",
            "synthetic",
            "--validate-only",
        ],
    )

    def unexpected_execution(*args, **kwargs):
        pytest.fail(
            "Validation-only mode executed an analysis."
        )

    monkeypatch.setattr(
        pipeline,
        "run_script",
        unexpected_execution,
    )

    pipeline.main()

    assert not (
        dataset_paths["evaluation_dir"]
        / "pipeline_summary.json"
    ).exists()

@pytest.mark.parametrize(
    "reuse",
    [True, False],
)
def test_central_pipeline_execution(
    dataset_paths,
    evaluation_config,
    monkeypatch,
    reuse,
):
    create_required_inputs(dataset_paths)
    create_existing_evaluation(dataset_paths)
    create_existing_sweep(dataset_paths)
    arguments = [
        "generate_part_c_results.py",
        "--dataset",
        "synthetic",
    ]

    if reuse:
        arguments.extend([
            "--skip-model-evaluation",
            "--skip-archetype-sweep",
        ])

    monkeypatch.setattr(
        sys,
        "argv",
        arguments,
    )

    executed_scripts = []

    # Simulate child script execution.
    def fake_run_script(
        name,
        filename,
        paths=None,
        config_path=None,
    ):
        executed_scripts.append(filename)

        assert paths == dataset_paths
        assert config_path == pipeline.CONFIG_PATH.resolve()
        return {
            "stage": name,
            "status": "completed",
            "seconds": 0.1,
        }

    # Replace actual execution with the simulated function.
    monkeypatch.setattr(
        pipeline,
        "run_script",
        fake_run_script,
    )

    pipeline.main()
    expected_scripts = []

    if not reuse:
        expected_scripts.append(
            "generate_model_evaluations.py"
        )

    expected_scripts.append(
        "generate_cross_model_results.py"
    )

    if not reuse:
        expected_scripts.append(
            "generate_archetype_sweep.py"
        )

    expected_scripts.extend([
        "generate_archetype_sweep_results.py",
        "generate_embedding_results.py",
        "verify_cross_model_results.py",
    ])

    # Verify the correct execution order.
    assert executed_scripts == expected_scripts
    summary_path = (
        dataset_paths["evaluation_dir"]
        / "pipeline_summary.json"
    )

    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text()
    )

    assert summary["pipeline_status"] == "partial"
    statuses = {
        stage["stage"]: stage["status"]
        for stage in summary["stages"]
    }

    expected_status = (
        "reused" if reuse else "completed"
    )

    assert (
        statuses["Model evaluation"]
        == expected_status
    )

    assert (
        statuses["Archetype sweep"]
        == expected_status
    )

    assert (
        statuses["Embedding analysis and visualizations"]
        == "completed"
    )

    assert (
        statuses["Consistency verification"]
        == "completed"
    )

    assert (
        statuses["Tuning and ablation analysis"]
        == "pending"
    )

# ============================================================
# SOURCE CODE SYNTAX VALIDATION
# ============================================================
def test_all_part_c_scripts_compile():
    # Verify every standalone Part C script has valid syntax.

    from pathlib import Path
    project_root = Path(__file__).resolve().parents[1]
    scripts = sorted(
        (project_root / "scripts").rglob("*.py")
    )

    assert scripts, "No Python scripts found"
    for path in scripts:
        compile(
            path.read_bytes(),
            str(path),
            "exec",
        )
def test_all_part_c_modules_compile():
    # Verify all evaluation and visualization modules.
    from pathlib import Path
    project_root = Path(__file__).resolve().parents[1]
    directories = [
        project_root / "archetyperec/evaluation",
        project_root / "archetyperec/visualization",
    ]

    for directory in directories:
        modules = sorted(directory.rglob("*.py"))
        assert modules, f"No modules found in {directory}"
        for path in modules:
            compile(
                path.read_bytes(),
                str(path),
                "exec",
            )

# ============================================================
# FAILED EXECUTION SUMMARY VERIFICATION
# ============================================================
def test_failed_execution_summary(dataset_paths):
    import json
    from scripts.generate_part_c_results import (
        save_execution_summary,
    )

    stages = [
        {
            "stage": "Model evaluation",
            "status": "completed",
            "seconds": 1.0,
        },
        {
            "stage": "Cross-model analysis",
            "status": "failed",
            "seconds": 0.5,
            "error": "Controlled test failure",
        },
    ]

    inventory = {
        "png_files": 0,
        "csv_files": 0,
        "empty_files": 0,
    }

    output_path = save_execution_summary(
        dataset_paths,
        stages,
        1.5,
        inventory,
        error=RuntimeError(
            "Controlled test failure"
        ),
    )

    with output_path.open() as file:

        summary = json.load(file)

    assert summary["pipeline_status"] == "failed"
    assert summary["error"] == (
        "Controlled test failure"
    )

    assert summary["stages"][-1]["status"] == (
        "failed"
    )


def test_failed_summary_replaces_previous_summary(
    dataset_paths,
):

    import json
    from scripts.generate_part_c_results import (
        save_execution_summary,
    )

    inventory = {
        "png_files": 0,
        "csv_files": 0,
        "empty_files": 0,
    }

    output_path = save_execution_summary(
        dataset_paths,
        [
            {
                "stage": "Model evaluation",
                "status": "completed",
                "seconds": 1.0,
            },
        ],
        1.0,
        inventory,
    )

    with output_path.open() as file:
        previous_summary = json.load(file)

    assert previous_summary["pipeline_status"] == (
        "partial"
    )

    save_execution_summary(
        dataset_paths,
        [
            {
                "stage": "Model evaluation",
                "status": "failed",
                "seconds": 0.2,
            },
        ],
        0.2,
        inventory,
        error=RuntimeError("New execution failed"),
    )

    with output_path.open() as file:
        updated_summary = json.load(file)

    assert updated_summary["pipeline_status"] == (
        "failed"
    )

    assert updated_summary["error"] == (
        "New execution failed"
    )

    assert updated_summary["total_seconds"] == 0.2
    assert not output_path.with_suffix(
        ".json.tmp"
    ).exists()

# ============================================================
# CENTRAL PIPELINE FAILURE PROPAGATION
# ============================================================
def test_central_pipeline_failure_propagation(
    dataset_paths,
    monkeypatch,
):

    create_required_inputs(dataset_paths)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--dataset",
            "synthetic",
        ],
    )

    executed_scripts = []
    def fake_run_script(
        name,
        filename,
        paths=None,
        config_path=None,
    ):

        executed_scripts.append(filename)
        if filename == "generate_cross_model_results.py":
            raise RuntimeError(
                "Controlled cross-model analysis failure"
            )

        return {
            "stage": name,
            "status": "completed",
            "seconds": 0.1,
        }

    monkeypatch.setattr(
        pipeline,
        "run_script",
        fake_run_script,
    )

    # Execute the pipeline and verify error propagation.
    with pytest.raises(
        RuntimeError,
        match="Controlled cross-model analysis failure",
    ):

        pipeline.main()

    # Verify that subsequent stages were not executed.
    assert executed_scripts == [
        "generate_model_evaluations.py",
        "generate_cross_model_results.py",
    ]

    # Verify that the failure summary was created.
    summary_path = (
        dataset_paths["evaluation_dir"]
        / "pipeline_summary.json"
    )

    assert summary_path.is_file()
    summary = json.loads(
        summary_path.read_text()
    )

    # Verify the overall pipeline status.
    assert summary["pipeline_status"] == "failed"
    assert summary["error"] == (
        "Controlled cross-model analysis failure"
    )

    assert len(summary["stages"]) == 2

    # Verify the successful first stage.
    first_stage = summary["stages"][0]

    assert first_stage["stage"] == "Model evaluation"
    assert first_stage["status"] == "completed"

    # Verify the failed second stage.
    failed_stage = summary["stages"][1]

    assert failed_stage["stage"] == "Cross-model analysis"
    assert failed_stage["status"] == "failed"
    assert failed_stage["error"] == (
        "Controlled cross-model analysis failure"
    )

    assert failed_stage["seconds"] >= 0
    assert summary["total_seconds"] >= 0

    # Verify that no temporary summary file remains.
    assert not summary_path.with_suffix(
        ".json.tmp"
    ).exists()

# ============================================================
# DATASET CONFIGURATION FORWARDING TESTS
# ============================================================
def test_explicit_configuration_arguments(monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_part_c_results.py",
            "--dataset",
            "synthetic",
            "--run-prefix",
            "synthetic_part_c",
            "--config",
            "configs/evaluation.yaml",
        ],
    )

    args = pipeline.parse_arguments()

    assert args.dataset == "synthetic"
    assert args.run_prefix == "synthetic_part_c"
    assert args.config == Path("configs/evaluation.yaml")

def test_child_script_configuration_forwarding(
    temporary_project,
    dataset_paths,
    monkeypatch,
):
    script_path = create_file(
        pipeline.SCRIPTS_DIR / "example.py",
        "print('success')",
    )

    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command,
            returncode=0,
        )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        fake_run,
    )

    result = pipeline.run_script(
        "Example analysis",
        "example.py",
        paths=dataset_paths,
        config_path=pipeline.CONFIG_PATH,
    )

    assert result["status"] == "completed"
    assert calls[0][0] == [
        sys.executable,
        "-u",
        str(script_path),
        "--dataset",
        "synthetic",
        "--run-prefix",
        "synthetic_part_c",
        "--config",
        str(pipeline.CONFIG_PATH.resolve()),
    ]

    assert calls[0][1]["check"] is True
    assert calls[0][1]["cwd"] == temporary_project