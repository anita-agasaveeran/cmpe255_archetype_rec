import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from archetyperec.evaluation.dataset_config import (
    load_dataset_configuration,
    resolve_dataset_paths as resolve_shared_dataset_paths,
    get_result_directory,
)

# ============================================================
# PROJECT CONFIGURATION
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
CONFIG_PATH = PROJECT_ROOT / "configs/evaluation.yaml"

SUPPORTED_DATASETS = (
    "synthetic",
    "dev",
    "full",
)

MODELS = (
    "popularity",
    "itemknn",
    "svd",
    "lightgcn",
)

# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================
def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Generate ArchetypeRec Part C "
            "evaluation and visualization results."
        )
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

    parser.add_argument(
        "--skip-model-evaluation",
        action="store_true",
        help="Reuse existing verified per-user results.",
    )

    parser.add_argument(
        "--skip-archetype-sweep",
        action="store_true",
        help="Reuse existing archetype sweep artifacts.",
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs without generating results.",
    )

    # Optional experimental inputs
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Directory containing experimental seeds.csv.",
    )

    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=None,
        help="Directory containing Optuna trials.csv.",
    )

    parser.add_argument(
        "--experimental-output-dir",
        type=Path,
        default=None,
        help="Separate destination for experimental results.",
    )

    parser.add_argument(
        "--experimental-seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Expected experimental seeds.",
    )

    parser.add_argument(
        "--allow-incomplete-experiments",
        action="store_true",
        help="Allow preliminary experimental results.",
    )

    args = parser.parse_args()
    has_experiments = (
        args.ablation_dir is not None
        or args.tuning_dir is not None
    )

    if has_experiments and args.experimental_output_dir is None:
        parser.error(
            "Experimental inputs require "
            "--experimental-output-dir."
        )

    if (
        args.experimental_output_dir is not None
        and not has_experiments
    ):

        parser.error(
            "Experimental output requires an ablation "
            "or tuning input directory."
        )

    if (
        len(set(args.experimental_seeds))
        != len(args.experimental_seeds)
        or any(
            seed < 0
            for seed in args.experimental_seeds
        )
    ):

        parser.error(
            "Experimental seeds must be unique "
            "nonnegative integers."
        )

    return args

# ============================================================
# LOAD EVALUATION CONFIGURATION
# ============================================================
def load_configuration(config_path=None):
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    config = load_dataset_configuration(path)

    required_sections = {
        "evaluation",
        "visualization",
        "paths",
        "datasets",
    }

    missing = required_sections - set(config)

    if missing:
        raise ValueError(
            f"Missing configuration sections: {missing}"
        )

    for section in required_sections:
        if not isinstance(config[section], dict):
            raise ValueError(
                f"Invalid configuration section: {section}"
            )

    required_paths = {
        "artifacts",
        "results",
        "training",
        "model_comparison",
        "statistical_tests",
        "user_segments",
        "beyond_accuracy",
        "tuning",
        "ablations",
        "archetypes",
        "clustering",
        "dimensionality_reduction",
        "tensorboard",
        "failure_cases",
    }

    missing_paths = (
        required_paths - set(config["paths"])
    )

    if missing_paths:
        raise ValueError(
            f"Missing configuration paths: {missing_paths}"
        )

    return config

# ============================================================
# RESOLVE DATASET PATHS
# ============================================================
def resolve_dataset_paths(dataset, config, run_prefix=None):
    # Support verified synthetic and full datasets.
    if dataset not in ("synthetic", "full"):
        raise ValueError(
            f"Dataset '{dataset}' is not integrated yet. "
            "Synthetic results will not be used as a substitute."
        )

    return resolve_shared_dataset_paths(
        dataset=dataset,
        config=config,
        project_root=PROJECT_ROOT,
        run_prefix=run_prefix,
    )

# ============================================================
# VALIDATE REQUIRED INPUT FILES
# ============================================================
def validate_inputs(paths, config):
    required_files = [
        paths["data_dir"] / "interactions.parquet",
        paths["data_dir"] / "items.parquet",
        paths["comparison_path"],
    ]

    for model in MODELS:
        run_dir = (
            paths["artifacts"]
            / f"{paths['run_prefix']}_{model}"
        )

        required_files.append(
            run_dir / "metrics.json"
        )

        if model in ("svd", "lightgcn"):
            required_files.extend([
                run_dir / "embeddings.npz",
                run_dir / "ids.npz",
                run_dir / "config.yaml",
            ])

    required_files.extend([
        paths["model_dir"] / "archetypes.npz",
        paths["model_dir"] / "archetypes.json",
        paths["model_dir"] / "items.parquet",
        paths["model_dir"] / "seen.npz",
    ])

    missing = [
        str(path)
        for path in required_files
        if not path.is_file()
        or path.stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            "Missing or empty input files:\n"
            + "\n".join(missing)
        )

    # Confirm evaluation settings match the trained run.
    with (
        paths["model_dir"] / "config.yaml"
    ).open() as file:

        run_config = yaml.safe_load(file)

    expected_ks = sorted(
        config["evaluation"]["k_values"]
    )

    actual_ks = sorted(
        run_config["eval"]["ks"]
    )

    if expected_ks != actual_ks:
        raise ValueError(
            "Evaluation K values do not match "
            "the original model configuration."
        )

    actual_data_dir = (
        PROJECT_ROOT
        / run_config["data"]["processed_dir"]
    ).resolve()

    if actual_data_dir != paths["data_dir"].resolve():
        raise ValueError(
            "The trained model uses a different dataset."
        )

    if tuple(config["evaluation"]["models"]) != MODELS:
        raise ValueError(
            "Configured models do not match the pipeline."
        )

    print("Required input files:", len(required_files))
    print("Dataset alignment: PASSED")
    print("Evaluation settings: PASSED")
    print("Input validation: PASSED")


# ============================================================
# VALIDATE EXISTING EVALUATION RESULTS
# ============================================================
def validate_existing_evaluation(paths):
    import pandas as pd
    directory = paths["evaluation_dir"]
    filenames = [
        "per_user_metrics.parquet",
        "recommendations.parquet",
        "metric_verification.csv",
        "model_comparison.csv",
    ]

    for filename in filenames:
        path = directory / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    verification = pd.read_csv(
        directory / "metric_verification.csv"
    )

    if len(verification) != 48:
        raise ValueError(
            "Expected 48 metric verification records."
        )

    if "passed" not in verification.columns:
        raise ValueError(
            "Missing metric verification status column."
        )

    if not verification["passed"].eq(True).all():
        raise ValueError(
            "Existing metric verification did not pass."
        )

    print("Existing evaluation files: PASSED")

# ============================================================
# VALIDATE EXISTING ARCHETYPE SWEEP
# =============================================================
def validate_existing_sweep(paths, config):
    directory = (
        paths["model_dir"] / "archetype_sweep"
    )

    required_files = [
        directory / "summary.csv"
    ]

    for k in config["evaluation"]["archetypes"]["k_values"]:
        required_files.extend([
            directory / f"k{k}.npz",
            directory / f"k{k}.json",
        ])

    for path in required_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    print("Existing archetype sweep files: PASSED")

# ============================================================
# VALIDATE EXPERIMENTAL INPUTS
# ============================================================
def validate_experimental_inputs(args):
    input_directories = []
    experimental_inputs = [
        (
            args.ablation_dir,
            "seeds.csv",
            "Ablation",
        ),
        (
            args.tuning_dir,
            "trials.csv",
            "Tuning",
        ),
    ]

    for directory, filename, label in experimental_inputs:
        if directory is None:
            continue

        directory = directory.resolve()
        if not directory.is_dir():
            raise FileNotFoundError(
                f"{label} directory not found: {directory}"
            )

        input_file = directory / filename
        if (
            not input_file.is_file()
            or input_file.stat().st_size == 0
        ):

            raise FileNotFoundError(
                f"Missing or empty experimental input: "
                f"{input_file}"
            )

        input_directories.append(directory)

    if not input_directories:
        return

    if args.experimental_output_dir is None:
        raise ValueError(
            "Experimental output directory is required."
        )

    output_dir = args.experimental_output_dir.resolve()
    for input_dir in input_directories:
        if (
            output_dir == input_dir
            or output_dir.is_relative_to(input_dir)
            or input_dir.is_relative_to(output_dir)
        ):

            raise ValueError(
                "Experimental output directory must not "
                "overlap an experimental input directory."
            )

    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(
                f"Invalid experimental output directory: "
                f"{output_dir}"
            )

        if any(output_dir.iterdir()):
            raise ValueError(
                "Experimental output directory must be empty. "
                "Choose a new directory to avoid stale results."
            )

    print("Experimental input validation: PASSED")

# ============================================================
# EXECUTE AN EXISTING PIPELINE SCRIPT
# ============================================================
def run_script(name, filename, paths=None, config_path=None):
    script_path = SCRIPTS_DIR / filename
    if not script_path.is_file():
        raise FileNotFoundError(script_path)

    print("\n" + "=" * 65, flush=True)
    print(name.upper(), flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()
    command = [sys.executable, "-u", str(script_path)]

    # Forward the same dataset and configuration to every core stage.
    if paths is not None:
        command.extend([
            "--dataset", paths["dataset"],
            "--run-prefix", paths["run_prefix"],
        ])

    if config_path is not None:
        command.extend(["--config", str(Path(config_path).resolve())])

    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    elapsed = time.perf_counter() - start
    print(f"\n{name}: PASSED")
    print(f"Execution time: {elapsed:.2f} seconds")

    return {
        "stage": name,
        "status": "completed",
        "seconds": round(elapsed, 2),
    }

# ============================================================
# OPTIONAL EXPERIMENTAL ANALYSIS
# ============================================================
def run_experimental_stage(args, config):
    stage_name = "Tuning and ablation analysis"

    if (
        args.ablation_dir is None
        and args.tuning_dir is None
    ):

        return {
            "stage": stage_name,
            "status": "pending",
            "seconds": 0,
            "reason": "Experimental inputs not supplied.",
        }

    # The current experimental generator requires both
    # tuning and ablation directories.
    if (
        args.ablation_dir is None
        or args.tuning_dir is None
    ):

        raise ValueError(
            "The experimental generator currently requires "
            "both --ablation-dir and --tuning-dir."
        )

    validate_experimental_inputs(args)
    script_path = (
        SCRIPTS_DIR / "generate_experimental_results.py"
    )

    if not script_path.is_file():
        raise FileNotFoundError(script_path)

    output_dir = args.experimental_output_dir.resolve()
    command = [
        sys.executable,
        "-u",
        str(script_path),
        "--ablation-dir",
        str(args.ablation_dir.resolve()),
        "--tuning-dir",
        str(args.tuning_dir.resolve()),
        "--output-dir",
        str(output_dir),
        "--metric",
        config["evaluation"]["primary_metric"],
        "--dpi",
        str(config["visualization"]["dpi"]),
        "--seeds",
        *map(str, args.experimental_seeds),
    ]

    if args.allow_incomplete_experiments:
        command.append("--allow-incomplete")

    print("\n" + "=" * 65, flush=True)
    print(stage_name.upper(), flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()
    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    summary_path = (
        output_dir / "experimental_summary.json"
    )

    if (
        not summary_path.is_file()
        or summary_path.stat().st_size == 0
    ):

        raise FileNotFoundError(summary_path)

    with summary_path.open() as file:
        summary = json.load(file)

    if not isinstance(summary, dict):
        raise ValueError(
            "Invalid experimental execution summary."
        )

    required_fields = {
        "generated_files",
        "png_files",
        "csv_files",
    }

    missing_fields = required_fields - set(summary)

    if missing_fields:
        raise ValueError(
            f"Missing experimental summary fields: "
            f"{missing_fields}"
        )

    generated_files = summary["generated_files"]

    if not isinstance(generated_files, list):
        raise ValueError(
            "Experimental generated files must be a list."
        )

    if not generated_files:
        raise ValueError(
            "No experimental output files generated."
        )

    for filename in generated_files:
        path = (output_dir / filename).resolve()

        if not path.is_relative_to(output_dir):
            raise ValueError(
                f"Invalid experimental output path: {path}"
            )

        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    elapsed = time.perf_counter() - start
    status = (
        "partial"
        if args.allow_incomplete_experiments
        else "completed"
    )

    print(f"\n{stage_name}: {status.upper()}")
    print(f"Execution time: {elapsed:.2f} seconds")

    return {
        "stage": stage_name,
        "status": status,
        "seconds": round(elapsed, 2),
        "experimental_summary": str(summary_path),
        "png_files": summary["png_files"],
        "csv_files": summary["csv_files"],
    }

# ============================================================
# DISPLAY RESULTS INVENTORY
# ============================================================
def summarize_results(paths):
    categories = (
        "training", "model_comparison", "statistical_tests",
        "user_segments", "beyond_accuracy", "archetypes",
        "clustering", "dimensionality_reduction", "tensorboard",
        "failure_cases",
    )
    png_files = set()
    csv_files = set()

    # Count only the selected dataset's core results.
    for category in categories:
        for cross_model in (False, True):
            directory = get_result_directory(
                paths, category, cross_model=cross_model
            )
            if directory.is_dir():
                png_files.update(directory.rglob("*.png"))
                csv_files.update(directory.rglob("*.csv"))

    empty_files = [
        str(path)
        for path in png_files | csv_files
        if path.stat().st_size == 0
    ]

    if empty_files:

        raise ValueError(
            f"Empty result files: {empty_files}"
        )

    return {
        "png_files": len(png_files),
        "csv_files": len(csv_files),
        "empty_files": len(empty_files),
    }

# ============================================================
# SAVE EXECUTION SUMMARY
# ============================================================
def save_execution_summary(
    paths,
    stages,
    elapsed,
    inventory,
    error=None,
):

    # Synthetic results are not the final real-data results.
    pipeline_status = "partial"

    if error is not None:
        pipeline_status = "failed"

    summary = {
        "dataset": paths["dataset"],
        "run_prefix": paths["run_prefix"],
        "pipeline_status": pipeline_status,
        "stages": stages,
        "inventory": inventory,
        "total_seconds": round(elapsed, 2),
    }

    if error is not None:
        summary["error"] = str(error)

    output_path = (
        paths["evaluation_dir"]
        / "pipeline_summary.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write to a temporary file before replacing the summary.
    temporary_path = output_path.with_suffix(".json.tmp")
    with temporary_path.open("w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    temporary_path.replace(output_path)
    print("\nExecution summary:", output_path)

    return output_path

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    args = parse_arguments()
    start = time.perf_counter()

    print("=" * 65)
    print("ARCHETYPEREC PART C EVALUATION PIPELINE")
    print("=" * 65)
    print("Requested dataset:", args.dataset)

    config_path = args.config.expanduser().resolve()
    config = load_configuration(config_path)
    paths = resolve_dataset_paths(
        args.dataset,
        config,
        run_prefix=args.run_prefix,
    )
    print("Evaluation configuration:", config_path)

    print("Run prefix:", paths["run_prefix"])
    print("Dataset directory:", paths["data_dir"])

    stages = []
    current_stage = "Input validation"
    stage_start = time.perf_counter()

    try:
        # Validate all required inputs before execution.
        validate_inputs(paths, config)

        if (
            args.ablation_dir is not None
            or args.tuning_dir is not None
        ):

            if (
                args.ablation_dir is None
                or args.tuning_dir is None
            ):

                raise ValueError(
                    "The experimental generator currently "
                    "requires both --ablation-dir "
                    "and --tuning-dir."
                )

            validate_experimental_inputs(args)

        if args.validate_only:
            print("\nINPUT VALIDATION COMPLETE")
            return

        # ====================================================
        # STAGE 1: MODEL EVALUATION
        # ====================================================
        current_stage = "Model evaluation"
        stage_start = time.perf_counter()

        if args.skip_model_evaluation or args.dataset == "full":
            validate_existing_evaluation(paths)
            stages.append({
                "stage": current_stage,
                "status": "reused",
                "seconds": 0,
            })

        else:
            stages.append(
                run_script(
                    current_stage,
                    "generate_model_evaluations.py",
                    paths=paths,
                    config_path=config_path,
                )
            )

        # ====================================================
        # STAGE 2: CROSS-MODEL ANALYSIS
        # ====================================================
        current_stage = "Cross-model analysis"
        stage_start = time.perf_counter()
        stages.append(
            run_script(
                current_stage,
                "generate_cross_model_results.py",
                paths=paths,
                config_path=config_path,
            )
        )

        # ====================================================
        # STAGE 3: ARCHETYPE SWEEP
        # ====================================================
        current_stage = "Archetype sweep"
        stage_start = time.perf_counter()

        if args.skip_archetype_sweep or args.dataset == "full":
            validate_existing_sweep(
                paths,
                config,
            )

            stages.append({
                "stage": current_stage,
                "status": "reused",
                "seconds": 0,
            })

        else:
            stages.append(
                run_script(
                    current_stage,
                    "generate_archetype_sweep.py",
                    paths=paths,
                    config_path=config_path,
                )
            )

        # ====================================================
        # STAGE 4: ARCHETYPE SWEEP VISUALIZATION
        # ====================================================
        current_stage = "Archetype sweep visualization"
        stage_start = time.perf_counter()
        stages.append(
            run_script(
                current_stage,
                "generate_archetype_sweep_results.py",
                paths=paths,
                config_path=config_path,
            )
        )

        # ====================================================
        # STAGE 5: EMBEDDING ANALYSIS
        # ====================================================
        current_stage = "Embedding analysis and visualizations"
        stage_start = time.perf_counter()
        stages.append(
            run_script(
                current_stage,
                "generate_embedding_results.py",
                paths=paths,
                config_path=config_path,
            )
        )

        # ====================================================
        # STAGE 6: CONSISTENCY VERIFICATION
        # ====================================================
        current_stage = "Consistency verification"
        stage_start = time.perf_counter()
        stages.append(
            run_script(
                current_stage,
                "verify_cross_model_results.py",
                paths=paths,
                config_path=config_path,
            )
        )

        # ====================================================
        # STAGE 7: OPTIONAL EXPERIMENTAL ANALYSIS
        # ====================================================
        current_stage = "Tuning and ablation analysis"
        stage_start = time.perf_counter()
        stages.append(
            run_experimental_stage(
                args,
                config,
            )
        )

        # ====================================================
        # RESULTS INVENTORY
        # ====================================================
        current_stage = "Results inventory"
        stage_start = time.perf_counter()
        inventory = summarize_results(paths)
        elapsed = time.perf_counter() - start
        save_execution_summary(
            paths,
            stages,
            elapsed,
            inventory,
        )

    except Exception as error:
        # Record the failed stage instead of retaining
        # an older successful execution summary.
        stages.append({
            "stage": current_stage,
            "status": "failed",
            "seconds": round(
                time.perf_counter() - stage_start,
                2,
            ),
            "error": str(error),
        })

        elapsed = time.perf_counter() - start

        if not args.validate_only:
            try:
                inventory = summarize_results(paths)

            except Exception:
                inventory = {
                    "png_files": None,
                    "csv_files": None,
                    "empty_files": None,
                }

            try:
                save_execution_summary(
                    paths,
                    stages,
                    elapsed,
                    inventory,
                    error=error,
                )

            except OSError as summary_error:
                print(
                    f"Unable to save execution summary: "
                    f"{summary_error}",
                    file=sys.stderr,
                )

        raise

    # ========================================================
    # FINAL EXECUTION SUMMARY
    # ========================================================
    print("\n" + "=" * 65)
    print("PIPELINE FOUNDATION SUMMARY")
    print("=" * 65)

    for stage in stages:
        print(
            f"{stage['stage']:<45}"
            f"{stage['status']}"
        )

    print("\nPNG files:", inventory["png_files"])
    print("CSV files:", inventory["csv_files"])
    print("Empty files:", inventory["empty_files"])
    print(
        f"Total execution time: {elapsed:.2f} seconds"
    )

    print(
        f"\nCORE {args.dataset.upper()} "
        "EVALUATION PIPELINE COMPLETE"
    )

    experimental_status = stages[-1]["status"]

    print(
        "Tuning and ablation analysis:",
        experimental_status,
    )

    print("Development dataset integration remains pending.")

# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print(
            f"\nPIPELINE ERROR: {error}",
            file=sys.stderr,
        )

        sys.exit(1)
