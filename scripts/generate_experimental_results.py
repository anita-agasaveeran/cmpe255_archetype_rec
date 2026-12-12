# Generate tuning and ablation results for Part C.

from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from archetyperec.evaluation.experimental_results import (
    load_csv,
    load_ablation_seeds,
    prepare_tuning_trials,
    summarize_tuning_trials,
    prepare_parameter_importance,
    summarize_seed_coverage,
    summarize_ablation_metrics,
    prepare_ablation_plot_data,
    summarize_archetype_experiments,
)

from archetyperec.visualization.ablation_plots import (
    generate_ablation_plots,
    generate_tuning_plots,
    safe_filename,
)

from archetyperec.visualization.training_plots import (
    save_figure,
)


DEFAULT_METRIC = "ndcg@20"

TUNING_PARAMETERS = (
    "lr",
    "reg",
    "dim",
    "layers",
    "batch_size",
    "edge_dropout",
    "svd_dim",
    "knn_neighbors",
    "assoc_min_support",
    "assoc_min_confidence",
    "assoc_max_len",
    "assoc_metric",
    "assoc_agg",
    "weight_decay",
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Generate Part C tuning and ablation "
            "visualizations from experimental results."
        )
    )

    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Directory containing seeds.csv",
    )

    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=None,
        help="Directory containing trials.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--metric",
        default=DEFAULT_METRIC,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )

    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    if (
        args.ablation_dir is None
        and args.tuning_dir is None
    ):
        parser.error(
            "Provide --ablation-dir or --tuning-dir"
        )

    if args.dpi <= 0:
        parser.error("DPI must be positive")

    if (
        len(set(args.seeds)) != len(args.seeds)
        or any(seed < 0 for seed in args.seeds)
    ):
        parser.error(
            "Seeds must be unique nonnegative integers"
        )

    return args


# ============================================================
# OUTPUT UTILITIES
# ============================================================

def print_heading(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def export_table(frame, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        output_path,
        index=False,
    )

    return output_path


def validate_output_files(paths):

    for path in paths:

        path = Path(path)

        if (
            not path.is_file()
            or path.stat().st_size == 0
        ):
            raise ValueError(
                f"Missing or empty output: {path}"
            )


# ============================================================
# HYPERPARAMETER IMPORTANCE
# ============================================================

def plot_parameter_importance(
    frame,
    output_path,
    dpi=300,
):

    data = prepare_parameter_importance(
        frame
    ).sort_values("importance")

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        data["param"],
        data["importance"],
        color="#3498DB",
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4,
    )

    ax.set_title(
        "Hyperparameter Importance",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("Hyperparameter")

    ax.set_xlim(
        0,
        max(
            data["importance"].max() * 1.25,
            0.1,
        ),
    )

    sns.despine(ax=ax)

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return Path(output_path)


# ============================================================
# PAIRED ABLATION DIFFERENCES
# ============================================================

def plot_paired_differences(
    summary,
    output_path,
    metric=DEFAULT_METRIC,
    dpi=300,
):

    data = summary.loc[
        summary["same_test_set"].eq(True)
        & summary["variant"].ne("default")
        & summary["delta_mean"].notna()
    ].copy()

    if data.empty:
        raise ValueError(
            "No paired ablation comparisons"
        )

    data = data.sort_values("delta_mean")

    colors = [
        "#2E8B57" if value >= 0
        else "#C65D5D"
        for value in data["delta_mean"]
    ]

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(
        figsize=(
            11,
            max(5, len(data) * 0.45),
        )
    )

    ax.barh(
        data["variant"],
        data["delta_mean"],
        color=colors,
        alpha=0.85,
    )

    # Error bars represent standard deviation across
    # paired seeds, not confidence intervals.

    available = data["delta_std"].notna()

    positions = np.arange(len(data))

    if available.any():

        ax.errorbar(
            data.loc[available, "delta_mean"],
            positions[available.to_numpy()],
            xerr=data.loc[available, "delta_std"],
            fmt="none",
            color="#333333",
            capsize=3,
        )

    ax.axvline(
        0,
        color="#555555",
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        "Paired Performance Differences",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        f"Change in Test {metric.upper()} "
        "Relative to Default"
    )

    ax.set_ylabel("Model Variant")

    ax.text(
        0.01,
        -0.12,
        "Error bars: standard deviation "
        "across paired seeds.",
        transform=ax.transAxes,
        fontsize=9,
    )

    sns.despine(ax=ax)

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return Path(output_path)


# ============================================================
# DATA PREPROCESSING EXPERIMENTS
# ============================================================

def plot_preprocessing_comparison(
    summary,
    output_path,
    metric=DEFAULT_METRIC,
    dpi=300,
):

    data = summary.loc[
        summary["group"].eq("data")
        | summary["variant"].eq("default")
    ].copy()

    if not data["group"].eq("data").any():
        raise ValueError(
            "No preprocessing experiments"
        )

    data = data.reset_index(drop=True)

    colors = [
        "#7F8C8D" if variant == "default"
        else "#3498DB"
        for variant in data["variant"]
    ]

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(
        figsize=(
            11,
            max(5, len(data) * 0.6),
        )
    )

    positions = np.arange(len(data))

    bars = ax.barh(
        positions,
        data["mean"],
        color=colors,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(data["variant"])

    available = data["std"].notna()

    if available.any():

        ax.errorbar(
            data.loc[available, "mean"],
            positions[available.to_numpy()],
            xerr=data.loc[available, "std"],
            fmt="none",
            color="#333333",
            capsize=3,
        )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=5,
    )

    ax.set_title(
        "Data Preprocessing Experiments",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        f"Mean Test {metric.upper()}"
    )

    ax.set_ylabel("Preprocessing Variant")

    ax.set_xlim(
        0,
        max(
            (
                data["mean"]
                + data["std"].fillna(0)
            ).max() * 1.25,
            0.1,
        ),
    )

    ax.text(
        0.01,
        -0.16,
        "Different test sets: descriptive "
        "comparison only.\n"
        "Error bars: standard deviation across seeds.",
        transform=ax.transAxes,
        fontsize=9,
    )

    sns.despine(ax=ax)

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return Path(output_path)


# ============================================================
# ARCHETYPE EXPERIMENTS
# ============================================================

def plot_archetype_experiment(
    summary,
    metric,
    output_path,
    dpi=300,
):

    data = summary.loc[
        summary["metric"].eq(metric)
    ].copy()

    if data.empty:
        raise ValueError(
            f"No archetype results for {metric}"
        )

    data = data.reset_index(drop=True)

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    positions = np.arange(len(data))

    ax.bar(
        positions,
        data["mean"],
        color="#3498DB",
    )

    available = data["std"].notna()

    if available.any():

        ax.errorbar(
            positions[available.to_numpy()],
            data.loc[available, "mean"],
            yerr=data.loc[available, "std"],
            fmt="none",
            color="#333333",
            capsize=4,
        )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        data["variant"],
        rotation=20,
        ha="right",
    )

    label = (
        metric.removeprefix("arch_")
        .replace("_", " ")
        .title()
    )

    ax.set_title(
        f"Archetype Experiments: {label}",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_ylabel(label)
    ax.set_xlabel("Archetype Variant")

    ax.text(
        0.01,
        -0.20,
        "Error bars: standard deviation across seeds.",
        transform=ax.transAxes,
        fontsize=9,
    )

    sns.despine(ax=ax)

    save_figure(
        fig,
        output_path,
        dpi=dpi,
    )

    return Path(output_path)


# ============================================================
# TUNING RESULT GENERATION
# ============================================================

def generate_tuning_results(
    input_dir,
    output_dir,
    metric=DEFAULT_METRIC,
    dpi=300,
):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    print_heading("HYPERPARAMETER TUNING")

    raw_trials = load_csv(
        input_dir / "trials.csv"
    )

    completed = prepare_tuning_trials(
        raw_trials,
        metric=metric,
    )

    summary = summarize_tuning_trials(
        raw_trials,
        metric=metric,
    )

    paths = []

    paths.append(
        export_table(
            completed,
            output_dir / "completed_trials.csv",
        )
    )

    paths.append(
        export_table(
            pd.DataFrame([summary]),
            output_dir / "tuning_summary.csv",
        )
    )

    paths.extend(
        generate_tuning_plots(
            frame=completed,
            output_dir=output_dir,
            parameters=TUNING_PARAMETERS,
            metric=f"val_{metric}",
            dpi=dpi,
        )
    )

    paths.append(
        output_dir / "best_tuning_trial.csv"
    )

    importance_path = (
        input_dir / "importance.csv"
    )

    if importance_path.is_file():

        importance = prepare_parameter_importance(
            load_csv(importance_path)
        )

        paths.append(
            export_table(
                importance,
                output_dir
                / "parameter_importance.csv",
            )
        )

        paths.append(
            plot_parameter_importance(
                importance,
                output_dir
                / "parameter_importance.png",
                dpi=dpi,
            )
        )

    else:

        print(
            "Optional importance.csv unavailable."
        )

    validate_output_files(paths)

    print(
        f"Total trials: {summary['total_trials']}"
    )

    print(
        "Completed trials: "
        f"{summary['completed_trials']}"
    )

    print(
        f"Best trial: {summary['best_trial']}"
    )

    print(
        "Best validation score: "
        f"{summary['best_validation_score']:.6f}"
    )

    print(f"Generated files: {len(paths)}")

    return paths


# ============================================================
# ABLATION RESULT GENERATION
# ============================================================

def generate_ablation_results(
    input_dir,
    output_dir,
    metric=DEFAULT_METRIC,
    expected_seeds=(0, 1, 2),
    require_complete=True,
    dpi=300,
):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    print_heading("ABLATION EXPERIMENTS")

    seeds = load_ablation_seeds(
        input_dir / "seeds.csv"
    )

    coverage = summarize_seed_coverage(
        seeds,
        expected_seeds=expected_seeds,
    )

    summary = summarize_ablation_metrics(
        seeds,
        metric=metric,
        expected_seeds=expected_seeds,
        require_complete=require_complete,
    )

    if not coverage["complete"].all():

        print(
            "WARNING: Experimental seed "
            "coverage is incomplete."
        )

    paths = []

    paths.append(
        export_table(
            coverage,
            output_dir / "seed_coverage.csv",
        )
    )

    paths.append(
        export_table(
            summary,
            output_dir / "experiment_metrics.csv",
        )
    )

    # Only plot comparable experiments with all
    # expected seeds present.

    complete_variants = set(
        coverage.loc[
            coverage["complete"],
            "variant",
        ]
    )

    complete_summary = summary.loc[
        summary["variant"].isin(
            complete_variants
        )
    ].copy()

    comparable = complete_summary.loc[
        complete_summary["same_test_set"].eq(True)
    ]

    has_baseline = (
        comparable["variant"]
        .eq("default")
        .any()
    )

    if has_baseline and len(comparable) > 1:

        plot_data = prepare_ablation_plot_data(
            complete_summary,
            metric=metric,
        )

        paths.append(
            export_table(
                plot_data,
                output_dir
                / "comparable_experiments.csv",
            )
        )

        paths.extend(
            generate_ablation_plots(
                frame=plot_data,
                output_dir=output_dir,
                metric=f"test_{metric}",
                dpi=dpi,
            )
        )

        paths.append(
            output_dir / "ablation_summary.csv"
        )

        paths.append(
            plot_paired_differences(
                comparable,
                output_dir
                / "paired_differences.png",
                metric=metric,
                dpi=dpi,
            )
        )

    if (
        has_baseline
        and complete_summary["group"]
        .eq("data").any()
    ):

        paths.append(
            plot_preprocessing_comparison(
                complete_summary,
                output_dir
                / "preprocessing_comparison.png",
                metric=metric,
                dpi=dpi,
            )
        )

    archetype_summary = (
        summarize_archetype_experiments(seeds)
    )

    if not archetype_summary.empty:

        paths.append(
            export_table(
                archetype_summary,
                output_dir
                / "archetype_experiments.csv",
            )
        )

        complete_archetypes = (
            archetype_summary.loc[
                archetype_summary["variant"]
                .isin(complete_variants)
                & archetype_summary["n_seeds"]
                .eq(len(expected_seeds))
            ]
        )

        for name in (
            complete_archetypes["metric"].unique()
        ):

            paths.append(
                plot_archetype_experiment(
                    complete_archetypes,
                    name,
                    output_dir
                    / (
                        "archetype_experiment_"
                        f"{safe_filename(name)}.png"
                    ),
                    dpi=dpi,
                )
            )

    validate_output_files(paths)

    print(
        f"Experimental runs: {len(seeds)}"
    )

    print(
        f"Variants: {seeds['variant'].nunique()}"
    )

    print(
        "Complete variants: "
        f"{coverage['complete'].sum()}"
    )

    print(f"Generated files: {len(paths)}")

    return paths


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    args = parse_arguments()

    output_dir = args.output_dir.resolve()

    input_dirs = [
        path.resolve()
        for path in (
            args.ablation_dir,
            args.tuning_dir,
        )
        if path is not None
    ]

    # Protect the original experimental results.

    for input_dir in input_dirs:

        if (
            output_dir == input_dir
            or output_dir.is_relative_to(input_dir)
            or input_dir.is_relative_to(output_dir)
        ):

            raise ValueError(
                "Output directory must be separate "
                "from experimental input directories."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = []

    if args.ablation_dir is not None:

        paths.extend(
            generate_ablation_results(
                input_dir=args.ablation_dir,
                output_dir=output_dir / "ablations",
                metric=args.metric,
                expected_seeds=tuple(args.seeds),
                require_complete=(
                    not args.allow_incomplete
                ),
                dpi=args.dpi,
            )
        )

    if args.tuning_dir is not None:

        paths.extend(
            generate_tuning_results(
                input_dir=args.tuning_dir,
                output_dir=output_dir / "tuning",
                metric=args.metric,
                dpi=args.dpi,
            )
        )

    validate_output_files(paths)

    summary = {
        "metric": args.metric,
        "expected_seeds": args.seeds,
        "allow_incomplete": args.allow_incomplete,
        "ablation_source": (
            str(args.ablation_dir.resolve())
            if args.ablation_dir
            else None
        ),
        "tuning_source": (
            str(args.tuning_dir.resolve())
            if args.tuning_dir
            else None
        ),
        "generated_files": [
            str(path.relative_to(output_dir))
            for path in paths
        ],
        "png_files": sum(
            path.suffix == ".png"
            for path in paths
        ),
        "csv_files": sum(
            path.suffix == ".csv"
            for path in paths
        ),
    }

    summary_path = (
        output_dir / "experimental_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2)
    )

    print_heading("EXPERIMENTAL RESULTS COMPLETE")
    print(f"PNG files: {summary['png_files']}")
    print(f"CSV files: {summary['csv_files']}")
    print(f"Output directory: {output_dir}")
    print(f"Execution summary: {summary_path}")


if __name__ == "__main__":
    try:
        main()

    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(
            f"ERROR: {error}"
        ) from error