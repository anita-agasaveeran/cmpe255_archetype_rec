# Hyperparameter tuning and ablation visualizations for Part C.

from __future__ import annotations
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from archetyperec.visualization.training_plots import (
    save_figure,
)

# ============================================================
# RESULT VALIDATION
# ============================================================
def validate_experiment_results(
    frame: pd.DataFrame,
    metric: str = "ndcg@20",
) -> None:
    # Validate experiment comparison results.
    required = {
        "experiment",
        "setting",
        metric,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing experiment columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(
            "Experiment results cannot be empty"
        )

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing experiment values")

    if frame.duplicated(
        ["experiment", "setting"]
    ).any():
        raise ValueError(
            "Duplicate experiment settings"
        )

    values = pd.to_numeric(
        frame[metric],
        errors="raise",
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite metric values")

    if not values.between(0, 1).all():
        raise ValueError(
            "Metric values must be between zero and one"
        )

def validate_tuning_results(
    frame: pd.DataFrame,
    metric: str = "ndcg@20",
) -> None:
    # Validate hyperparameter tuning trials.
    required = {
        "trial",
        metric,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing tuning columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Tuning results cannot be empty")

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing tuning values")

    trials = pd.to_numeric(
        frame["trial"],
        errors="raise",
    )

    if (
        not np.isfinite(trials).all()
        or (trials < 0).any()
        or (trials % 1 != 0).any()
    ):
        raise ValueError("Invalid trial numbers")

    if trials.duplicated().any():
        raise ValueError("Duplicate tuning trials")

    values = pd.to_numeric(
        frame[metric],
        errors="raise",
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite metric values")

    if not values.between(0, 1).all():
        raise ValueError(
            "Metric values must be between zero and one"
        )

# ============================================================
# RESULT LOADING
# ============================================================
def load_experiment_results(
    path: str | Path,
    metric: str = "ndcg@20",
) -> pd.DataFrame:
    # Load standardized ablation experiment results.
    frame = pd.read_csv(path)
    validate_experiment_results(
        frame,
        metric=metric,
    )

    return frame

def load_tuning_results(
    path: str | Path,
    metric: str = "ndcg@20",
) -> pd.DataFrame:
    # Load completed hyperparameter tuning trials.
    frame = pd.read_csv(path)
    validate_tuning_results(
        frame,
        metric=metric,
    )

    return frame

# ============================================================
# EXPERIMENT SUMMARY
# ============================================================
def summarize_ablation_results(
    frame: pd.DataFrame,
    metric: str = "ndcg@20",
) -> pd.DataFrame:
    # Identify the best setting for each experiment.
    validate_experiment_results(
        frame,
        metric=metric,
    )

    data = frame.copy()
    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    rows = []
    for experiment, group in data.groupby(
        "experiment",
        sort=False,
    ):
        best = group.loc[group[metric].idxmax()]
        worst = group.loc[group[metric].idxmin()]
        rows.append({
            "experiment": experiment,
            "best_setting": best["setting"],
            "best_score": float(best[metric]),
            "worst_setting": worst["setting"],
            "worst_score": float(worst[metric]),
            "score_range": float(
                best[metric] - worst[metric]
            ),
            "n_settings": int(len(group)),
            "metric": metric,
        })

    return pd.DataFrame(rows)

# ============================================================
# ABLATION COMPARISON PLOTS
# ============================================================
def plot_ablation_experiment(
    frame: pd.DataFrame,
    experiment: str,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Compare settings within one ablation experiment.
    validate_experiment_results(
        frame,
        metric=metric,
    )

    data = frame.loc[
        frame["experiment"] == experiment
    ].copy()

    if data.empty:
        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    numeric_settings = pd.to_numeric(
        data["setting"],
        errors="coerce",
    )

    if numeric_settings.notna().all():
        data["_order"] = numeric_settings
        data = data.sort_values("_order")

    data = data.reset_index(drop=True)
    best_index = data[metric].idxmax()
    colors = [
        "#2E8B57" if index == best_index
        else "#3498DB"
        for index in data.index
    ]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(data))
    bars = ax.bar(
        positions,
        data[metric],
        color=colors,
        width=0.65,
        edgecolor="white",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
        fontsize=10,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        data["setting"].astype(str),
        rotation=15,
        ha="right",
    )

    title = experiment.replace("_", " ").title()
    ax.set_title(
        f"{title}: Ablation Comparison",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Experimental Setting")
    ax.set_ylabel(metric.upper())
    ax.set_ylim(
        0,
        max(
            float(data[metric].max()) * 1.20,
            0.1,
        ),
    )

    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# ABLATION SUMMARY VISUALIZATION
# ============================================================
def plot_ablation_summary(
    frame: pd.DataFrame,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Compare metric variation across ablation experiments.
    summary = summarize_ablation_results(
        frame,
        metric=metric,
    )

    summary = summary.sort_values("score_range")
    labels = (
        summary["experiment"]
        .str.replace("_", " ")
        .str.title()
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(
        figsize=(11, max(5, len(summary) * 0.65)),
    )

    bars = ax.barh(
        labels,
        summary["score_range"],
        color="#3498DB",
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
    )

    ax.set_title(
        "Performance Variation Across Ablation Experiments",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        f"Best Minus Worst {metric.upper()}"
    )

    ax.set_ylabel("Experiment")
    ax.set_xlim(
        0,
        max(
            float(summary["score_range"].max()) * 1.25,
            0.01,
        ),
    )

    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)
    return output_path

# ============================================================
# HYPERPARAMETER TUNING HISTORY
# ============================================================
def plot_tuning_history(
    frame: pd.DataFrame,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    # Plot trial performance and best observed score.
    validate_tuning_results(
        frame,
        metric=metric,
    )

    data = frame.copy()
    data["trial"] = pd.to_numeric(
        data["trial"],
        errors="raise",
    )

    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    data = data.sort_values("trial")
    data["best_so_far"] = data[metric].cummax()
    best = data.loc[data[metric].idxmax()]
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(
        data["trial"],
        data[metric],
        color="#3498DB",
        alpha=0.8,
        label="Trial Score",
    )

    ax.step(
        data["trial"],
        data["best_so_far"],
        where="post",
        color="#2E8B57",
        linewidth=2,
        label="Best Score So Far",
    )

    ax.scatter(
        best["trial"],
        best[metric],
        color="#E67E22",
        marker="*",
        s=180,
        zorder=5,
        label="Best Trial",
    )

    ax.set_title(
        "Hyperparameter Tuning History",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Trial Number")
    ax.set_ylabel(metric.upper())
    ax.legend()
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# HYPERPARAMETER COMPARISON
# ============================================================
def plot_hyperparameter_comparison(
    frame: pd.DataFrame,
    parameter: str,
    output_path: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> Path:
    #Compare observed trial scores across parameter values.
    validate_tuning_results(
        frame,
        metric=metric,
    )

    if parameter not in frame.columns:
        raise ValueError(
            f"Unknown hyperparameter: {parameter}"
        )

    data = frame.dropna(
        subset=[parameter]
    ).copy()

    if data.empty:
        raise ValueError(
            "No available hyperparameter values"
        )

    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    numeric = pd.to_numeric(
        data[parameter],
        errors="coerce",
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    if numeric.notna().all():
        if not np.isfinite(numeric).all():
            plt.close(fig)
            raise ValueError(
                "Non-finite hyperparameter values"
            )

        ax.scatter(
            numeric,
            data[metric],
            color="#3498DB",
            alpha=0.75,
        )

        if (
            parameter.lower() in {
                "lr",
                "learning_rate",
                "weight_decay",
                "regularization",
                "reg",
            }
            and (numeric > 0).all()
        ):
            ax.set_xscale("log")

    else:
        sns.stripplot(
            data=data,
            x=parameter,
            y=metric,
            color="#3498DB",
            jitter=True,
            ax=ax,
        )

        ax.tick_params(
            axis="x",
            labelrotation=20,
        )

    label = parameter.replace("_", " ").title()
    ax.set_title(
        f"{label} vs. Recommendation Performance",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(label)
    ax.set_ylabel(metric.upper())
    sns.despine(ax=ax)
    output_path = Path(output_path)
    save_figure(fig, output_path, dpi=dpi)

    return output_path

# ============================================================
# OUTPUT FILE NAMING
# ============================================================
def safe_filename(value: str) -> str:
    # Convert experiment names into safe filenames.
    result = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        str(value),
    ).strip("_").lower()

    if not result:
        raise ValueError("Invalid output filename")

    return result

# ============================================================
# GENERATE ALL ABLATION PLOTS
# ============================================================
def generate_ablation_plots(
    frame: pd.DataFrame,
    output_dir: str | Path,
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> list[Path]:
    # Generate individual and summary ablation figures.
    validate_experiment_results(
        frame,
        metric=metric,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiments = frame["experiment"].unique()
    filenames = [
        f"ablation_{safe_filename(experiment)}.png"
        for experiment in experiments
    ]

    if len(set(filenames)) != len(filenames):
        raise ValueError(
            "Experiment filenames are not unique"
        )

    paths = []
    for experiment, filename in zip(
        experiments,
        filenames,
    ):
        paths.append(
            plot_ablation_experiment(
                frame=frame,
                experiment=experiment,
                output_path=output_dir / filename,
                metric=metric,
                dpi=dpi,
            )
        )

    paths.append(
        plot_ablation_summary(
            frame=frame,
            output_path=output_dir / "ablation_summary.png",
            metric=metric,
            dpi=dpi,
        )
    )

    summary_path = output_dir / "ablation_summary.csv"
    summarize_ablation_results(
        frame,
        metric=metric,
    ).to_csv(
        summary_path,
        index=False,
    )

    return paths

# ============================================================
# GENERATE ALL TUNING PLOTS
# ============================================================
def generate_tuning_plots(
    frame: pd.DataFrame,
    output_dir: str | Path,
    parameters=(
        "lr",
        "dim",
        "layers",
        "weight_decay",
        "batch_size",
    ),
    metric: str = "ndcg@20",
    dpi: int = 300,
) -> list[Path]:
    # Generate tuning history and parameter comparisons.
    validate_tuning_results(
        frame,
        metric=metric,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = [
        plot_tuning_history(
            frame=frame,
            output_path=output_dir / "tuning_history.png",
            metric=metric,
            dpi=dpi,
        )
    ]

    for parameter in parameters:
        if parameter not in frame.columns:
            continue

        if frame[parameter].isna().all():
            continue

        paths.append(
            plot_hyperparameter_comparison(
                frame=frame,
                parameter=parameter,
                output_path=(
                    output_dir
                    / f"tuning_{safe_filename(parameter)}.png"
                ),
                metric=metric,
                dpi=dpi,
            )
        )

    data = frame.copy()
    data[metric] = pd.to_numeric(
        data[metric],
        errors="raise",
    )

    best = data.loc[[data[metric].idxmax()]]
    best.to_csv(
        output_dir / "best_tuning_trial.csv",
        index=False,
    )

    return paths