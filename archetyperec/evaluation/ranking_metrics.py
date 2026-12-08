# Ranking Metric Utilities For Part C Evaluation & Visualization

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_MODELS = ("popularity", "itemknn", "svd", "lightgcn")
DEFAULT_K_VALUES = (10, 20, 50)
DEFAULT_METRICS = ("recall", "precision", "hit", "ndcg")

def metric_columns(
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> list[str]:
    # Return the expected ranking metric column names.
    return [
        f"{metric}@{k}"
        for k in ks
        for metric in metrics
    ]

def validate_metric_values(
    frame: pd.DataFrame,
    columns: list[str],
) -> None:
    # Ensure ranking metrics are numeric and between zero and one.
    missing = [column for column in columns if column not in frame.columns]

    if missing:
        raise ValueError(f"Missing metric columns: {missing}")

    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise")
        array = values.to_numpy(dtype=float)

        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {column}")

        if ((array < 0) | (array > 1)).any():
            raise ValueError(f"Values outside [0, 1] in {column}")

def validate_comparison(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
    models=DEFAULT_MODELS,
) -> None:
    """Validate aggregate model comparison results."""
    if frame.empty:
        raise ValueError("Model comparison is empty")

    if "model" not in frame.columns:
        raise ValueError("Missing model column")

    if frame["model"].isna().any():
        raise ValueError("Missing model names")

    if frame["model"].duplicated().any():
        raise ValueError("Duplicate model names")

    missing_models = set(models) - set(frame["model"])

    if missing_models:
        raise ValueError(f"Missing models: {sorted(missing_models)}")

    validate_metric_values(
        frame,
        metric_columns(ks, metrics),
    )


def load_model_comparison(
    path: str | Path,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
    models=DEFAULT_MODELS,
) -> pd.DataFrame:
    # Load and validate a model comparison CSV.
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Comparison file not found: {path}")

    frame = pd.read_csv(path)
    validate_comparison(frame, ks, metrics, models)

    return frame


def load_run_metrics(path: str | Path) -> dict:
    # Load metrics from an existing model run.
    path = Path(path)

    if path.is_dir():
        path = path / "metrics.json"

    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Metrics file must contain a JSON object")

    if "test" not in data or not isinstance(data["test"], dict):
        raise ValueError("Missing test metrics")

    return data

def comparison_to_long(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> pd.DataFrame:
    # Convert wide comparison results into plotting-friendly rows.
    if "model" not in frame.columns:
        raise ValueError("Missing model column")

    columns = metric_columns(ks, metrics)
    validate_metric_values(frame, columns)

    result = frame.melt(
        id_vars=["model"],
        value_vars=columns,
        var_name="metric_at_k",
        value_name="value",
    )

    parts = result["metric_at_k"].str.split("@", n=1, expand=True)
    result["metric"] = parts[0]
    result["k"] = parts[1].astype(int)
    result["value"] = pd.to_numeric(result["value"])

    return result[["model", "metric", "k", "value"]]

def validate_per_user_metrics(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> None:
    # Validate the provisional per-user evaluation format.
    if frame.empty:
        raise ValueError("Per-user metrics are empty")

    required = {"user_id", "model"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if frame[["user_id", "model"]].isna().any().any():
        raise ValueError("Missing user IDs or model names")

    if frame.duplicated(subset=["user_id", "model"]).any():
        raise ValueError("Duplicate user-model pairs")

    validate_metric_values(
        frame,
        metric_columns(ks, metrics),
    )


def summarize_per_user_metrics(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
) -> pd.DataFrame:
    # Calculate mean ranking metrics for each model.
    validate_per_user_metrics(frame, ks, metrics)

    columns = metric_columns(ks, metrics)

    numeric = frame.copy()
    numeric[columns] = numeric[columns].apply(pd.to_numeric)

    summary = (
        numeric.groupby("model", sort=False)[columns]
        .mean()
        .reset_index()
    )

    counts = numeric.groupby("model")["user_id"].nunique()
    summary["n_users"] = summary["model"].map(counts)

    return summary