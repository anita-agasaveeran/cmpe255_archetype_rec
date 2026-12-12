# Experimental result processing for Part C.

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_METRIC = "ndcg@20"
EXPECTED_SEEDS = (0, 1, 2)
EXPERIMENT_GROUPS = (
    "model",
    "data",
    "archetypes",
)

TRIAL_STATES = (
    "COMPLETE",
    "PRUNED",
    "FAIL",
    "RUNNING",
    "WAITING",
)

# ============================================================
# FILE LOADING AND VALIDATION
# ============================================================
def load_csv(path: str | Path) -> pd.DataFrame:
    # Load a nonempty experimental CSV file.

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Experimental file not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"Experimental file is empty: {path}"
        )

    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError(
            f"Experimental results are empty: {path}"
        )

    return frame


def require_columns(frame, columns):
    # Verify that required columns exist.

    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )


def validate_integer_values(values, name):
    # Validate nonnegative integer identifiers.

    numeric = pd.to_numeric(
        values,
        errors="raise",
    )

    if (
        numeric.isna().any()
        or not np.isfinite(numeric).all()
        or (numeric < 0).any()
        or (numeric % 1 != 0).any()
    ):
        raise ValueError(
            f"Invalid {name} values"
        )

    return numeric.astype(int)


def validate_metric_values(values, name):
    # Validate recommendation metrics.

    numeric = pd.to_numeric(
        values,
        errors="raise",
    )

    if (
        numeric.isna().any()
        or not np.isfinite(numeric).all()
        or not numeric.between(0, 1).all()
    ):
        raise ValueError(
            f"Invalid metric values: {name}"
        )

    return numeric.astype(float)


# ============================================================
# TUNING RESULTS
# ============================================================

def prepare_tuning_trials(
    frame: pd.DataFrame,
    metric: str = DEFAULT_METRIC,
) -> pd.DataFrame:
    # Convert completed Optuna trials into Part C format.

    require_columns(
        frame,
        ["number", "state", "value"],
    )

    if frame.empty:
        raise ValueError("No tuning trials available")

    data = frame.copy()

    data["number"] = validate_integer_values(
        data["number"],
        "trial number",
    )

    if data["number"].duplicated().any():
        raise ValueError("Duplicate trial numbers")

    data["state"] = (
        data["state"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    unknown_states = (
        set(data["state"]) - set(TRIAL_STATES)
    )

    if unknown_states:
        raise ValueError(
            f"Unknown trial states: {sorted(unknown_states)}"
        )

    completed = data.loc[
        data["state"] == "COMPLETE"
    ].copy()

    if completed.empty:
        raise ValueError(
            "No completed tuning trials"
        )

    validation_metric = f"val_{metric}"

    # Part B's trials.csv already holds every validation metric
    # by name (val_ndcg@20, val_recall@10, ...); Optuna's
    # "value" is the objective, equal to val_ndcg@20. Use the
    # named column when it exists and keep "value" as
    # "objective"; otherwise "value" is the score.

    if validation_metric in completed.columns:

        score_column = validation_metric

        rename_columns = {
            "number": "trial",
            "value": "objective",
        }

    else:

        score_column = "value"

        rename_columns = {
            "number": "trial",
            "value": validation_metric,
        }

    completed[score_column] = validate_metric_values(
        completed[score_column],
        "validation score",
    )

    for column in completed.columns:

        if column.startswith("model."):

            rename_columns[column] = (
                column.removeprefix("model.")
            )

    renamed = completed.rename(
        columns=rename_columns
    )

    if renamed.columns.duplicated().any():
        raise ValueError(
            "Duplicate standardized tuning columns"
        )

    renamed = renamed.sort_values(
        "trial"
    ).reset_index(drop=True)

    renamed["best_so_far"] = (
        renamed[validation_metric].cummax()
    )

    return renamed


def summarize_tuning_trials(
    frame: pd.DataFrame,
    metric: str = DEFAULT_METRIC,
) -> dict:
    # Summarize completed and incomplete trials.

    completed = prepare_tuning_trials(
        frame,
        metric=metric,
    )

    states = (
        frame["state"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    validation_metric = f"val_{metric}"

    best = completed.loc[
        completed[validation_metric].idxmax()
    ]

    return {
        "total_trials": int(len(frame)),
        "completed_trials": int(
            (states == "COMPLETE").sum()
        ),
        "pruned_trials": int(
            (states == "PRUNED").sum()
        ),
        "failed_trials": int(
            (states == "FAIL").sum()
        ),
        "running_trials": int(
            (states == "RUNNING").sum()
        ),
        "waiting_trials": int(
            (states == "WAITING").sum()
        ),
        "best_trial": int(best["trial"]),
        "best_validation_score": float(
            best[validation_metric]
        ),
        "mean_validation_score": float(
            completed[validation_metric].mean()
        ),
        "metric": validation_metric,
    }


def load_tuning_trials(
    path: str | Path,
    metric: str = DEFAULT_METRIC,
) -> pd.DataFrame:
    # Load and standardize Optuna trial results.

    return prepare_tuning_trials(
        load_csv(path),
        metric=metric,
    )


def prepare_parameter_importance(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    # Validate exported hyperparameter importance.

    require_columns(
        frame,
        ["param", "importance"],
    )

    if frame.empty:
        raise ValueError(
            "Parameter importance is empty"
        )

    data = frame.copy()

    if data["param"].isna().any():
        raise ValueError(
            "Missing parameter names"
        )

    data["param"] = (
        data["param"]
        .astype(str)
        .str.strip()
        .str.removeprefix("model.")
    )

    if data["param"].eq("").any():
        raise ValueError(
            "Empty parameter names"
        )

    if data["param"].duplicated().any():
        raise ValueError(
            "Duplicate parameter names"
        )

    data["importance"] = validate_metric_values(
        data["importance"],
        "importance",
    )

    if not np.isclose(
        data["importance"].sum(),
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            "Parameter importance must sum to one"
        )

    return data.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# ABLATION RESULTS
# ============================================================

def parse_overrides(value):
    # Convert serialized configuration overrides.

    if isinstance(value, dict):
        return value

    try:

        result = json.loads(value)

    except (TypeError, ValueError) as error:

        raise ValueError(
            f"Invalid experiment overrides: {value}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError(
            "Experiment overrides must be a dictionary"
        )

    return result


def validate_ablation_seeds(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    # Validate individual ablation runs.

    require_columns(
        frame,
        [
            "variant",
            "group",
            "seed",
            "overrides",
        ],
    )

    if frame.empty:
        raise ValueError(
            "No ablation results available"
        )

    data = frame.copy()

    required = [
        "variant",
        "group",
        "seed",
        "overrides",
    ]

    if data[required].isna().any().any():
        raise ValueError(
            "Missing ablation identifiers"
        )

    data["variant"] = (
        data["variant"].astype(str).str.strip()
    )

    data["group"] = (
        data["group"].astype(str).str.strip()
    )

    if data["variant"].eq("").any():
        raise ValueError(
            "Empty variant names"
        )

    data["seed"] = validate_integer_values(
        data["seed"],
        "seed",
    )

    if data.duplicated(
        ["variant", "seed"]
    ).any():
        raise ValueError(
            "Duplicate variant and seed combinations"
        )

    unknown_groups = (
        set(data["group"]) - set(EXPERIMENT_GROUPS)
    )

    if unknown_groups:
        raise ValueError(
            f"Unknown experiment groups: {sorted(unknown_groups)}"
        )

    data["parsed_overrides"] = (
        data["overrides"].map(parse_overrides)
    )

    for variant, group in data.groupby("variant"):

        if group["group"].nunique() != 1:
            raise ValueError(
                f"Inconsistent group for {variant}"
            )

        configurations = {
            json.dumps(value, sort_keys=True)
            for value in group["parsed_overrides"]
        }

        if len(configurations) != 1:
            raise ValueError(
                f"Inconsistent overrides for {variant}"
            )

    baseline = data.loc[
        data["variant"] == "default"
    ]

    if baseline.empty:
        raise ValueError(
            "Missing default experiment"
        )

    if not baseline["group"].eq("model").all():
        raise ValueError(
            "Default experiment must belong to model group"
        )

    if any(baseline["parsed_overrides"]):
        raise ValueError(
            "Default experiment must have empty overrides"
        )

    return data


def load_ablation_seeds(
    path: str | Path,
) -> pd.DataFrame:
    # Load individual ablation runs.

    return validate_ablation_seeds(
        load_csv(path)
    )


def summarize_seed_coverage(
    frame: pd.DataFrame,
    expected_seeds=EXPECTED_SEEDS,
) -> pd.DataFrame:
    # Identify missing or unexpected experimental seeds.

    data = validate_ablation_seeds(frame)

    expected = set(expected_seeds)

    if not expected:
        raise ValueError(
            "Expected seeds cannot be empty"
        )

    rows = []

    for variant, group in data.groupby(
        "variant",
        sort=False,
    ):

        observed = set(group["seed"])

        missing = sorted(expected - observed)

        unexpected = sorted(observed - expected)

        rows.append({
            "variant": variant,
            "group": group["group"].iloc[0],
            "n_seeds": len(observed),
            "observed_seeds": ",".join(
                map(str, sorted(observed))
            ),
            "missing_seeds": ",".join(
                map(str, missing)
            ),
            "unexpected_seeds": ",".join(
                map(str, unexpected)
            ),
            "complete": not missing and not unexpected,
        })

    return pd.DataFrame(rows)


# ============================================================
# EXPERIMENT COMPARISON
# ============================================================

def summarize_ablation_metrics(
    frame: pd.DataFrame,
    metric: str = DEFAULT_METRIC,
    expected_seeds=EXPECTED_SEEDS,
    require_complete: bool = True,
) -> pd.DataFrame:
    # Calculate performance across experimental seeds.

    data = validate_ablation_seeds(frame)

    metric_column = f"test_{metric}"

    require_columns(
        data,
        [metric_column],
    )

    # Archetype-only experiments do not change ranking.

    ranking = data.loc[
        data["group"] != "archetypes"
    ].copy()

    ranking[metric_column] = validate_metric_values(
        ranking[metric_column],
        metric_column,
    )

    coverage = summarize_seed_coverage(
        data,
        expected_seeds=expected_seeds,
    )

    if require_complete:

        incomplete = coverage.loc[
            ~coverage["complete"],
            "variant",
        ].tolist()

        if incomplete:
            raise ValueError(
                f"Incomplete experimental seeds: {incomplete}"
            )

    baseline = ranking.loc[
        ranking["variant"] == "default",
        ["seed", metric_column],
    ].rename(
        columns={
            metric_column: "baseline_score"
        }
    )

    rows = []

    for variant, group in ranking.groupby(
        "variant",
        sort=False,
    ):

        experiment_group = group["group"].iloc[0]

        values = group[metric_column]

        same_test_set = experiment_group == "model"

        delta_mean = np.nan
        delta_std = np.nan
        n_paired_seeds = 0

        # Only model experiments are directly comparable.

        if same_test_set:

            paired = group.merge(
                baseline,
                on="seed",
                how="inner",
                validate="one_to_one",
            )

            differences = (
                paired[metric_column]
                - paired["baseline_score"]
            )

            n_paired_seeds = len(differences)

            if n_paired_seeds:

                delta_mean = float(
                    differences.mean()
                )

            if n_paired_seeds > 1:

                delta_std = float(
                    differences.std(ddof=1)
                )

        rows.append({
            "variant": variant,
            "group": experiment_group,
            "metric": metric_column,
            "n_seeds": len(values),
            "mean": float(values.mean()),
            "std": (
                float(values.std(ddof=1))
                if len(values) > 1
                else np.nan
            ),
            "same_test_set": same_test_set,
            "n_paired_seeds": n_paired_seeds,
            "delta_mean": delta_mean,
            "delta_std": delta_std,
            "overrides": group["overrides"].iloc[0],
        })

    return pd.DataFrame(rows)


def prepare_ablation_plot_data(
    summary: pd.DataFrame,
    metric: str = DEFAULT_METRIC,
) -> pd.DataFrame:
    # Convert comparable experiments into plotting format.

    require_columns(
        summary,
        [
            "variant",
            "group",
            "mean",
            "same_test_set",
            "overrides",
        ],
    )

    comparable = summary.loc[
        summary["group"].eq("model")
        & summary["same_test_set"].eq(True)
    ].copy()

    baseline = comparable.loc[
        comparable["variant"] == "default"
    ]

    if len(baseline) != 1:
        raise ValueError(
            "Expected one default summary"
        )

    baseline_score = float(
        baseline["mean"].iloc[0]
    )

    metric_column = f"test_{metric}"

    rows = []

    experiments = {}

    for _, row in comparable.iterrows():

        if row["variant"] == "default":
            continue

        overrides = parse_overrides(
            row["overrides"]
        )

        if len(overrides) == 1:

            key, value = next(
                iter(overrides.items())
            )

            experiment = key.replace(
                "model.",
                "",
                1,
            )

            setting = str(value)

        else:

            experiment = "combined_model_settings"

            setting = str(row["variant"])

        experiments.setdefault(
            experiment,
            [],
        ).append({
            "experiment": experiment,
            "setting": setting,
            metric_column: float(row["mean"]),
        })

    for experiment, settings in experiments.items():

        rows.append({
            "experiment": experiment,
            "setting": "Default",
            metric_column: baseline_score,
        })

        rows.extend(settings)

    result = pd.DataFrame(
        rows,
        columns=[
            "experiment",
            "setting",
            metric_column,
        ],
    )

    if result.duplicated(
        ["experiment", "setting"]
    ).any():
        raise ValueError(
            "Duplicate standardized experiment settings"
        )

    return result


# ============================================================
# ARCHETYPE EXPERIMENTS
# ============================================================

def summarize_archetype_experiments(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    # Summarize archetype-only experimental metrics.

    data = validate_ablation_seeds(frame)

    archetypes = data.loc[
        data["group"] == "archetypes"
    ].copy()

    columns = [
        "variant",
        "metric",
        "n_seeds",
        "mean",
        "std",
    ]

    if archetypes.empty:
        return pd.DataFrame(columns=columns)

    metric_columns = [
        column
        for column in archetypes.columns
        if column.startswith("arch_")
        and pd.api.types.is_numeric_dtype(
            archetypes[column]
        )
    ]

    rows = []

    for variant, group in archetypes.groupby(
        "variant",
        sort=False,
    ):

        for metric in metric_columns:

            values = group[metric].dropna()

            if values.empty:
                continue

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite archetype metric: {metric}"
                )

            rows.append({
                "variant": variant,
                "metric": metric,
                "n_seeds": len(values),
                "mean": float(values.mean()),
                "std": (
                    float(values.std(ddof=1))
                    if len(values) > 1
                    else np.nan
                ),
            })

    return pd.DataFrame(
        rows,
        columns=columns,
    )