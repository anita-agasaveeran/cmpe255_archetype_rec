# Statistical evaluation utilities for Part C.

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from archetyperec.evaluation.ranking_metrics import (
    DEFAULT_MODELS,
    DEFAULT_K_VALUES,
    DEFAULT_METRICS,
    metric_columns,
    validate_per_user_metrics,
)

# ============================================================
# INPUT VALIDATION
# ============================================================
def validate_scores(values) -> np.ndarray:
    # Validate a collection of ranking metric scores.
    scores = np.asarray(values, dtype=float)

    if scores.ndim != 1:
        raise ValueError("Scores must be one-dimensional")

    if scores.size == 0:
        raise ValueError("Scores cannot be empty")

    if not np.isfinite(scores).all():
        raise ValueError("Scores contain non-finite values")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be between 0 and 1")

    return scores

# ============================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================
def bootstrap_confidence_interval(
    values,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    random_seed: int = 42,
) -> dict:
    # Estimate a confidence interval for the mean score.
    scores = validate_scores(values)

    if scores.size < 2:
        raise ValueError("At least two scores are required")

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level")

    if n_bootstrap < 1:
        raise ValueError("Bootstrap samples must be positive")

    rng = np.random.default_rng(random_seed)
    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=float,
    )

    for index in range(n_bootstrap):
        sample = rng.choice(
            scores,
            size=scores.size,
            replace=True,
        )

        bootstrap_means[index] = sample.mean()

    alpha = 1 - confidence_level
    lower = np.quantile(
        bootstrap_means,
        alpha / 2,
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2,
    )

    return {
        "mean": float(scores.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": confidence_level,
        "n_users": int(scores.size),
        "n_bootstrap": n_bootstrap,
    }

# ============================================================
# PAIRED WILCOXON SIGNED-RANK TEST
# ============================================================
def paired_wilcoxon_test(
    reference_scores,
    baseline_scores,
    alternative: str = "two-sided",
) -> dict:
    # Compare scores from the same users across two models.
    reference = validate_scores(reference_scores)
    baseline = validate_scores(baseline_scores)

    if reference.size != baseline.size:
        raise ValueError("Paired scores must have equal lengths")

    if reference.size < 2:
        raise ValueError("At least two paired scores are required")

    if alternative not in {
        "two-sided",
        "greater",
        "less",
    }:
        raise ValueError("Invalid test alternative")

    differences = reference - baseline

    if np.all(differences == 0):
        statistic = 0.0
        p_value = 1.0

    else:
        result = wilcoxon(
            differences,
            alternative=alternative,
            zero_method="wilcox",
        )

        statistic = float(result.statistic)
        p_value = float(result.pvalue)

    reference_mean = float(reference.mean())
    baseline_mean = float(baseline.mean())
    mean_difference = float(differences.mean())

    relative_improvement = (
        mean_difference / baseline_mean * 100
        if baseline_mean > 0
        else np.nan
    )

    return {
        "statistic": statistic,
        "p_value": p_value,
        "reference_mean": reference_mean,
        "baseline_mean": baseline_mean,
        "mean_difference": mean_difference,
        "relative_improvement_pct": relative_improvement,
        "n_users": int(reference.size),
        "alternative": alternative,
    }

# ============================================================
# HOLM MULTIPLE TESTING CORRECTION
# ============================================================
def holm_correction(p_values) -> np.ndarray:
    # Adjust p-values using the Holm-Bonferroni method.
    values = np.asarray(p_values, dtype=float)

    if values.ndim != 1:
        raise ValueError("P-values must be one-dimensional")

    if values.size == 0:
        raise ValueError("P-values cannot be empty")

    if not np.isfinite(values).all():
        raise ValueError("P-values contain non-finite values")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("P-values must be between 0 and 1")

    n_tests = values.size
    order = np.argsort(values)
    sorted_values = values[order]

    adjusted = sorted_values * (
        n_tests - np.arange(n_tests)
    )

    adjusted = np.maximum.accumulate(adjusted)
    adjusted = np.clip(adjusted, 0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted

    return result

# ============================================================
# PER-USER MODEL ALIGNMENT
# ============================================================
def align_model_scores(
    frame: pd.DataFrame,
    reference_model: str,
    baseline_model: str,
    metric: str,
) -> pd.DataFrame:
    # Align model scores using matching user IDs.
    required = {
        "user_id",
        "model",
        metric,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if reference_model == baseline_model:
        raise ValueError("Models must be different")

    reference = frame.loc[
        frame["model"] == reference_model,
        ["user_id", metric],
    ].copy()

    baseline = frame.loc[
        frame["model"] == baseline_model,
        ["user_id", metric],
    ].copy()

    if reference.empty or baseline.empty:
        raise ValueError("Model scores are missing")

    if (
        reference["user_id"].isna().any()
        or baseline["user_id"].isna().any()
    ):
        raise ValueError("Missing user IDs")

    if (
        reference["user_id"].duplicated().any()
        or baseline["user_id"].duplicated().any()
    ):
        raise ValueError("Duplicate user IDs")

    if set(reference["user_id"]) != set(baseline["user_id"]):
        raise ValueError("Models have different evaluation users")

    reference = reference.rename(
        columns={metric: "reference_score"}
    )

    baseline = baseline.rename(
        columns={metric: "baseline_score"}
    )

    aligned = reference.merge(
        baseline,
        on="user_id",
        how="inner",
        validate="one_to_one",
    )

    aligned["reference_score"] = validate_scores(
        aligned["reference_score"]
    )

    aligned["baseline_score"] = validate_scores(
        aligned["baseline_score"]
    )

    return aligned

# ============================================================
# MODEL CONFIDENCE INTERVAL SUMMARY
# ============================================================
def summarize_confidence_intervals(
    frame: pd.DataFrame,
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    random_seed: int = 42,
) -> pd.DataFrame:
    # Calculate confidence intervals for each model and metric.
    validate_per_user_metrics(
        frame,
        ks=ks,
        metrics=metrics,
    )

    columns = metric_columns(
        ks=ks,
        metrics=metrics,
    )

    results = []

    for model, group in frame.groupby("model", sort=False):
        for column in columns:
            metric, k = column.split("@")

            summary = bootstrap_confidence_interval(
                group[column],
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
                random_seed=random_seed,
            )

            results.append({
                "model": model,
                "metric": metric,
                "k": int(k),
                "metric_at_k": column,
                **summary,
            })

    return pd.DataFrame(results)

# ============================================================
# MODEL STATISTICAL COMPARISON
# ============================================================
def compare_models_statistically(
    frame: pd.DataFrame,
    reference_model: str = "lightgcn",
    baseline_models=(
        "popularity",
        "itemknn",
        "svd",
    ),
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
    significance_level: float = 0.05,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    # Compare the reference model against all selected baselines.
    validate_per_user_metrics(
        frame,
        ks=ks,
        metrics=metrics,
    )

    if not 0 < significance_level < 1:
        raise ValueError("Invalid significance level")

    baseline_models = tuple(baseline_models)
    if not baseline_models:
        raise ValueError("At least one baseline is required")

    if reference_model in baseline_models:
        raise ValueError("Reference model cannot be a baseline")

    if len(set(baseline_models)) != len(baseline_models):
        raise ValueError("Duplicate baseline models")

    required_models = {
        reference_model,
        *baseline_models,
    }

    missing_models = required_models - set(frame["model"])
    if missing_models:
        raise ValueError(
            f"Missing models: {sorted(missing_models)}"
        )

    columns = metric_columns(
        ks=ks,
        metrics=metrics,
    )

    results = []

    for baseline_model in baseline_models:
        for column in columns:
            metric, k = column.split("@")
            aligned = align_model_scores(
                frame=frame,
                reference_model=reference_model,
                baseline_model=baseline_model,
                metric=column,
            )

            comparison = paired_wilcoxon_test(
                reference_scores=aligned["reference_score"],
                baseline_scores=aligned["baseline_score"],
                alternative=alternative,
            )

            results.append({
                "reference_model": reference_model,
                "baseline_model": baseline_model,
                "metric": metric,
                "k": int(k),
                "metric_at_k": column,
                **comparison,
            })

    result = pd.DataFrame(results)
    result["adjusted_p_value"] = holm_correction(
        result["p_value"]
    )

    result["significant"] = (
        result["adjusted_p_value"] < significance_level
    )

    result["significance_level"] = significance_level
    result["correction"] = "holm"

    return result

# ============================================================
# STATISTICAL RESULT EXPORTS
# ============================================================
def export_statistical_results(
    frame: pd.DataFrame,
    output_dir: str | Path,
    reference_model: str = "lightgcn",
    baseline_models=(
        "popularity",
        "itemknn",
        "svd",
    ),
    ks=DEFAULT_K_VALUES,
    metrics=DEFAULT_METRICS,
    confidence_level: float = 0.95,
    significance_level: float = 0.05,
    n_bootstrap: int = 2000,
    random_seed: int = 42,
    alternative: str = "two-sided",
) -> list[Path]:
    # Generate and export statistical evaluation results.
    output_dir = Path(output_dir)

    confidence_intervals = summarize_confidence_intervals(
        frame=frame,
        ks=ks,
        metrics=metrics,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
    )

    statistical_results = compare_models_statistically(
        frame=frame,
        reference_model=reference_model,
        baseline_models=baseline_models,
        ks=ks,
        metrics=metrics,
        significance_level=significance_level,
        alternative=alternative,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    confidence_path = (
        output_dir / "confidence_intervals.csv"
    )

    significance_path = (
        output_dir / "statistical_significance.csv"
    )

    confidence_intervals.to_csv(
        confidence_path,
        index=False,
    )

    statistical_results.to_csv(
        significance_path,
        index=False,
    )

    return [
        confidence_path,
        significance_path,
    ]