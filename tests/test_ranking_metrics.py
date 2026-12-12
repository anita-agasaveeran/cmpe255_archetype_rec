# Automated tests for Part C ranking metric utilities.

import json
import numpy as np
import pandas as pd
import pytest
from archetyperec.evaluation.ranking_metrics import (
    DEFAULT_MODELS,
    comparison_to_long,
    load_model_comparison,
    load_run_metrics,
    metric_columns,
    summarize_per_user_metrics,
    validate_comparison,
    validate_metric_values,
    validate_per_user_metrics,
)

@pytest.fixture
def comparison():
    data = {"model": list(DEFAULT_MODELS)}
    for column in metric_columns():
        data[column] = [0.2, 0.3, 0.25, 0.4]

    return pd.DataFrame(data)

@pytest.fixture
def per_user():
    data = {
        "user_id": ["u1", "u2", "u1", "u2"],
        "model": [
            "popularity",
            "popularity",
            "lightgcn",
            "lightgcn",
        ],
    }

    for column in metric_columns():
        data[column] = [0.2, 0.4, 0.6, 0.8]

    return pd.DataFrame(data)

def test_metric_columns():
    columns = metric_columns()

    assert len(columns) == 12
    assert "recall@10" in columns
    assert "precision@20" in columns
    assert "ndcg@50" in columns

def test_validate_comparison(comparison):
    validate_comparison(comparison)

def test_missing_metric_column(comparison):
    frame = comparison.drop(columns=["ndcg@20"])
    with pytest.raises(ValueError, match="Missing metric columns"):
        validate_comparison(frame)

def test_invalid_metric_value(comparison):
    comparison.loc[0, "recall@10"] = 1.5
    with pytest.raises(ValueError, match="outside"):
        validate_comparison(comparison)

def test_non_finite_metric_value(comparison):
    comparison.loc[0, "ndcg@20"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        validate_metric_values(comparison, ["ndcg@20"])

def test_duplicate_models(comparison):
    frame = pd.concat(
        [comparison, comparison.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate model"):
        validate_comparison(frame)

def test_missing_model(comparison):
    frame = comparison[
        comparison["model"] != "lightgcn"
    ]

    with pytest.raises(ValueError, match="Missing models"):
        validate_comparison(frame)

def test_load_model_comparison(tmp_path, comparison):
    path = tmp_path / "comparison.csv"
    comparison.to_csv(path, index=False)

    loaded = load_model_comparison(path)
    assert len(loaded) == 4
    assert "ndcg@20" in loaded.columns

def test_missing_comparison_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_comparison(tmp_path / "missing.csv")

def test_load_run_metrics(tmp_path):
    path = tmp_path / "metrics.json"
    data = {
        "model": "lightgcn",
        "test": {"ndcg@20": 0.4},
        "history": [],
    }

    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_run_metrics(path)

    assert loaded["model"] == "lightgcn"
    assert loaded["test"]["ndcg@20"] == pytest.approx(0.4)

def test_comparison_to_long(comparison):
    result = comparison_to_long(comparison)
    assert len(result) == 48
    assert set(result["k"]) == {10, 20, 50}
    assert set(result["metric"]) == {
        "recall",
        "precision",
        "hit",
        "ndcg",
    }

    assert list(result.columns) == [
        "model",
        "metric",
        "k",
        "value",
    ]

def test_validate_per_user_metrics(per_user):
    validate_per_user_metrics(per_user)

def test_duplicate_user_model_pairs(per_user):
    frame = pd.concat(
        [per_user, per_user.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate user-model"):
        validate_per_user_metrics(frame)

def test_missing_user_id(per_user):
    frame = per_user.drop(columns=["user_id"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_per_user_metrics(frame)


def test_summarize_per_user_metrics(per_user):
    result = summarize_per_user_metrics(per_user)
    result = result.set_index("model")

    assert result.loc["popularity", "ndcg@20"] == pytest.approx(0.3)
    assert result.loc["lightgcn", "ndcg@20"] == pytest.approx(0.7)
    assert result.loc["popularity", "n_users"] == 2
    assert result.loc["lightgcn", "n_users"] == 2