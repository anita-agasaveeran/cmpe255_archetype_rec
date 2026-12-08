# Automated tests for Part C visualizations.

import json
import pandas as pd
import pytest
from archetyperec.evaluation.statistical_tests import (
    summarize_confidence_intervals,
)

from archetyperec.visualization.training_plots import (
    load_training_history,
    find_best_epoch,
    plot_training_loss,
    plot_validation_metrics,
    plot_early_stopping,
    generate_training_plots,
)

from archetyperec.visualization.metric_plots import (
    prepare_comparison_data,
    plot_metric_comparison,
    plot_metrics_vs_k,
    generate_model_comparison_plots,
    prepare_confidence_interval_data,
    plot_metric_confidence_intervals,
    generate_confidence_interval_plots,
)

from archetyperec.visualization.ablation_plots import (
    validate_experiment_results,
    validate_tuning_results,
    load_experiment_results,
    load_tuning_results,
    summarize_ablation_results,
    plot_ablation_experiment,
    plot_ablation_summary,
    plot_tuning_history,
    plot_hyperparameter_comparison,
    generate_ablation_plots,
    generate_tuning_plots,
)

# ============================================================
# TRAINING DATA FIXTURES
# ============================================================
@pytest.fixture
def training_history():
    # Create controlled training data for visualization tests.
    return [
        {
            "epoch": 1,
            "bpr_loss": 0.68,
        },
        {
            "epoch": 2,
            "bpr_loss": 0.54,
            "val_ndcg@10": 0.18,
            "val_ndcg@20": 0.21,
            "val_ndcg@50": 0.28,
            "val_recall@10": 0.25,
            "val_recall@20": 0.35,
            "val_recall@50": 0.50,
        },
        {
            "epoch": 3,
            "bpr_loss": 0.43,
        },
        {
            "epoch": 4,
            "bpr_loss": 0.35,
            "val_ndcg@10": 0.20,
            "val_ndcg@20": 0.24,
            "val_ndcg@50": 0.30,
            "val_recall@10": 0.28,
            "val_recall@20": 0.38,
            "val_recall@50": 0.53,
        },
        {
            "epoch": 5,
            "bpr_loss": 0.32,
        },
        {
            "epoch": 6,
            "bpr_loss": 0.30,
            "val_ndcg@10": 0.19,
            "val_ndcg@20": 0.22,
            "val_ndcg@50": 0.29,
            "val_recall@10": 0.26,
            "val_recall@20": 0.36,
            "val_recall@50": 0.51,
        },
    ]


@pytest.fixture
def metrics_file(tmp_path, training_history):
    # Create a temporary metrics.json file.
    path = tmp_path / "metrics.json"

    data = {
        "model": "lightgcn",
        "test": {
            "ndcg@20": 0.27,
        },
        "history": training_history,
    }

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return path


# ============================================================
# MODEL COMPARISON FIXTURES
# ============================================================

@pytest.fixture
def model_comparison():
    # Create controlled model comparison results.
    frame = pd.DataFrame({
        "model": [
            "popularity",
            "itemknn",
            "svd",
            "lightgcn",
        ],
    })

    for k in (10, 20, 50):
        frame[f"recall@{k}"] = [
            0.18, 0.26, 0.20, 0.28
        ]

        frame[f"precision@{k}"] = [
            0.05, 0.07, 0.06, 0.08
        ]

        frame[f"hit@{k}"] = [
            0.52, 0.67, 0.60, 0.70
        ]

        frame[f"ndcg@{k}"] = [
            0.17, 0.24, 0.19, 0.27
        ]

    return frame
@pytest.fixture
def comparison_file(tmp_path, model_comparison):
    # Create a temporary model comparison CSV.
    path = tmp_path / "comparison.csv"
    model_comparison.to_csv(
        path,
        index=False,
    )

    return path

# ============================================================
# SHARED TEST UTILITIES
# ============================================================
def assert_valid_png(path):
    # Verify that an output file exists and has a PNG signature.
    assert path.is_file()
    assert path.stat().st_size > 0
    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

# ============================================================
# TRAINING HISTORY TESTS
# ============================================================

def test_load_training_history(metrics_file):
    history = load_training_history(metrics_file)
    assert len(history) == 6
    assert history["epoch"].tolist() == [1, 2, 3, 4, 5, 6]
    assert history["bpr_loss"].iloc[0] == pytest.approx(0.68)
def test_find_best_epoch(metrics_file):
    history = load_training_history(metrics_file)
    epoch, score = find_best_epoch(
        history,
        metric="ndcg@20",
    )

    assert epoch == 4
    assert score == pytest.approx(0.24)

def test_missing_training_history(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({
            "test": {},
            "history": [],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing or empty"):
        load_training_history(path)

def test_missing_training_columns(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({
            "test": {},
            "history": [{"epoch": 1}],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing training columns"):
        load_training_history(path)

def test_duplicate_training_epochs(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({
            "test": {},
            "history": [
                {"epoch": 1, "bpr_loss": 0.6},
                {"epoch": 1, "bpr_loss": 0.5},
            ],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate training epochs"):
        load_training_history(path)

def test_missing_validation_metric():
    history = pd.DataFrame({
        "epoch": [1, 2],
        "bpr_loss": [0.6, 0.5],
    })

    with pytest.raises(ValueError, match="Validation metric not found"):
        find_best_epoch(history)

# ============================================================
# TRAINING VISUALIZATION TESTS
# ============================================================
def test_plot_training_loss(metrics_file, tmp_path):
    history = load_training_history(metrics_file)
    path = plot_training_loss(
        history,
        tmp_path / "training_loss.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_validation_ndcg(metrics_file, tmp_path):
    history = load_training_history(metrics_file)
    path = plot_validation_metrics(
        history,
        tmp_path / "validation_ndcg.png",
        metric="ndcg",
        ks=(10, 20, 50),
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_validation_recall(metrics_file, tmp_path):
    history = load_training_history(metrics_file)
    path = plot_validation_metrics(
        history,
        tmp_path / "validation_recall.png",
        metric="recall",
        ks=(10, 20, 50),
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_early_stopping(metrics_file, tmp_path):
    history = load_training_history(metrics_file)
    path = plot_early_stopping(
        history,
        tmp_path / "early_stopping.png",
        metric="ndcg@20",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_training_plots(metrics_file, tmp_path):
    output_dir = tmp_path / "figures"
    paths = generate_training_plots(
        metrics_path=metrics_file,
        output_dir=output_dir,
        dpi=80,
    )

    expected = {
        "training_loss.png",
        "validation_ndcg.png",
        "validation_recall.png",
        "early_stopping.png",
    }

    assert len(paths) == 4
    assert {path.name for path in paths} == expected

    for path in paths:
        assert_valid_png(path)

# ============================================================
# MODEL COMPARISON VALIDATION TESTS
# ============================================================
def test_prepare_comparison_data(model_comparison):
    data = prepare_comparison_data(model_comparison)
    assert len(data) == 48
    assert set(data["metric"]) == {
        "recall",
        "precision",
        "hit",
        "ndcg",
    }

    assert set(data["k"]) == {10, 20, 50}
    assert set(data["model_label"]) == {
        "Popularity",
        "Item-kNN",
        "PureSVD",
        "LightGCN",
    }

    assert data["value"].between(0, 1).all()

def test_unknown_comparison_model(model_comparison):
    frame = model_comparison.copy()
    frame.loc[0, "model"] = "unknown_model"
    with pytest.raises(
        ValueError,
        match="Unknown recommendation model",
    ):
        prepare_comparison_data(frame)

def test_invalid_comparison_metric(model_comparison, tmp_path):
    with pytest.raises(
        ValueError,
        match="Unsupported metric",
    ):
        plot_metric_comparison(
            frame=model_comparison,
            metric="invalid_metric",
            output_path=tmp_path / "invalid.png",
            dpi=80,
        )

def test_missing_comparison_metric(model_comparison):
    frame = model_comparison.drop(
        columns=["recall@20"]
    )

    with pytest.raises(
        ValueError,
        match="Missing metric columns",
    ):
        prepare_comparison_data(frame)

# ============================================================
# MODEL COMPARISON VISUALIZATION TESTS
# ============================================================
def test_plot_recall_comparison(model_comparison, tmp_path):
    path = plot_metric_comparison(
        frame=model_comparison,
        metric="recall",
        output_path=tmp_path / "recall_comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_precision_comparison(model_comparison, tmp_path):
    path = plot_metric_comparison(
        frame=model_comparison,
        metric="precision",
        output_path=tmp_path / "precision_comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_hit_rate_comparison(model_comparison, tmp_path):
    path = plot_metric_comparison(
        frame=model_comparison,
        metric="hit",
        output_path=tmp_path / "hit_rate_comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_ndcg_comparison(model_comparison, tmp_path):
    path = plot_metric_comparison(
        frame=model_comparison,
        metric="ndcg",
        output_path=tmp_path / "ndcg_comparison.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_metrics_vs_k(model_comparison, tmp_path):
    path = plot_metrics_vs_k(
        frame=model_comparison,
        output_path=tmp_path / "metrics_vs_k.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_model_comparison_plots(comparison_file, tmp_path):
    output_dir = tmp_path / "comparison_figures"
    paths = generate_model_comparison_plots(
        comparison_path=comparison_file,
        output_dir=output_dir,
        dpi=80,
    )

    expected = {
        "recall_comparison.png",
        "precision_comparison.png",
        "hit_rate_comparison.png",
        "ndcg_comparison.png",
        "metrics_vs_k.png",
    }

    assert len(paths) == 5
    assert {path.name for path in paths} == expected

    for path in paths:
        assert_valid_png(path)

# ============================================================
# TUNING AND ABLATION VISUALIZATION TESTS
# ============================================================
from archetyperec.visualization.ablation_plots import (
    validate_experiment_results,
    validate_tuning_results,
    load_experiment_results,
    load_tuning_results,
    summarize_ablation_results,
    plot_ablation_experiment,
    plot_ablation_summary,
    plot_tuning_history,
    plot_hyperparameter_comparison,
    generate_ablation_plots,
    generate_tuning_plots,
)

@pytest.fixture
def ablation_results():
    return pd.DataFrame({
        "experiment": [
            "layers",
            "layers",
            "layers",
            "outlier_removal",
            "outlier_removal",
        ],
        "setting": [
            "0",
            "1",
            "2",
            "disabled",
            "enabled",
        ],
        "ndcg@20": [
            0.20,
            0.24,
            0.28,
            0.25,
            0.28,
        ],
    })

@pytest.fixture
def tuning_results():
    return pd.DataFrame({
        "trial": [0, 1, 2, 3, 4],
        "lr": [
            0.001,
            0.005,
            0.01,
            0.02,
            0.05,
        ],
        "dim": [16, 32, 64, 32, 64],
        "layers": [1, 2, 3, 2, 1],
        "ndcg@20": [
            0.21,
            0.24,
            0.28,
            0.26,
            0.22,
        ],
    })

def test_validate_experiment_results(
    ablation_results,
):

    validate_experiment_results(ablation_results)

def test_missing_experiment_columns(
    ablation_results,
):

    invalid = ablation_results.drop(
        columns="setting"
    )

    with pytest.raises(
        ValueError,
        match="Missing experiment columns",
    ):
        validate_experiment_results(invalid)

def test_duplicate_experiment_settings(
    ablation_results,
):

    invalid = pd.concat(
        [ablation_results, ablation_results],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate experiment settings",
    ):
        validate_experiment_results(invalid)

def test_invalid_experiment_metric(
    ablation_results,
):

    invalid = ablation_results.copy()
    invalid.loc[0, "ndcg@20"] = 1.5
    with pytest.raises(
        ValueError,
        match="between zero and one",
    ):
        validate_experiment_results(invalid)

def test_validate_tuning_results(
    tuning_results,
):

    validate_tuning_results(tuning_results)

def test_duplicate_tuning_trials(
    tuning_results,
):

    invalid = tuning_results.copy()
    invalid.loc[1, "trial"] = 0
    with pytest.raises(
        ValueError,
        match="Duplicate tuning trials",
    ):
        validate_tuning_results(invalid)

def test_load_experiment_results(
    ablation_results,
    tmp_path,
):

    path = tmp_path / "ablation.csv"
    ablation_results.to_csv(path, index=False)
    result = load_experiment_results(path)
    assert len(result) == 5

def test_load_tuning_results(
    tuning_results,
    tmp_path,
):

    path = tmp_path / "tuning.csv"
    tuning_results.to_csv(path, index=False)
    result = load_tuning_results(path)
    assert len(result) == 5

def test_summarize_ablation_results(
    ablation_results,
):

    result = summarize_ablation_results(
        ablation_results
    ).set_index("experiment")

    assert len(result) == 2
    assert result.loc[
        "layers", "best_setting"
    ] == "2"

    assert result.loc[
        "layers", "best_score"
    ] == pytest.approx(0.28)

    assert result.loc[
        "layers", "score_range"
    ] == pytest.approx(0.08)

def test_plot_ablation_experiment(
    ablation_results,
    tmp_path,
):

    path = plot_ablation_experiment(
        frame=ablation_results,
        experiment="layers",
        output_path=tmp_path / "layers.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_ablation_summary(
    ablation_results,
    tmp_path,
):

    path = plot_ablation_summary(
        frame=ablation_results,
        output_path=tmp_path / "summary.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_tuning_history(
    tuning_results,
    tmp_path,
):

    path = plot_tuning_history(
        frame=tuning_results,
        output_path=tmp_path / "history.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_plot_hyperparameter_comparison(
    tuning_results,
    tmp_path,
):

    path = plot_hyperparameter_comparison(
        frame=tuning_results,
        parameter="lr",
        output_path=tmp_path / "lr.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_ablation_plots(
    ablation_results,
    tmp_path,
):
    paths = generate_ablation_plots(
        frame=ablation_results,
        output_dir=tmp_path,
        dpi=80,
    )

    expected = {
        "ablation_layers.png",
        "ablation_outlier_removal.png",
        "ablation_summary.png",
    }

    assert len(paths) == 3
    assert {path.name for path in paths} == expected
    for path in paths:
        assert_valid_png(path)

    assert (tmp_path / "ablation_summary.csv").is_file()

def test_generate_tuning_plots(
    tuning_results,
    tmp_path,
):

    paths = generate_tuning_plots(
        frame=tuning_results,
        output_dir=tmp_path,
        dpi=80,
    )

    assert len(paths) == 4
    assert {
        path.name for path in paths
    } == {
        "tuning_history.png",
        "tuning_lr.png",
        "tuning_dim.png",
        "tuning_layers.png",
    }

    for path in paths:
        assert_valid_png(path)

    best = pd.read_csv(
        tmp_path / "best_tuning_trial.csv"
    )

    assert best.iloc[0]["trial"] == 2
    assert best.iloc[0]["ndcg@20"] == (
        pytest.approx(0.28)
    )

# ============================================================
# CONFIDENCE INTERVAL VISUALIZATION TESTS
# ============================================================
@pytest.fixture
def confidence_test_scores():
    # Create controlled per-user recommendation scores.
    rows = []

    model_scores = {
        "popularity": 0.10,
        "itemknn": 0.20,
        "svd": 0.15,
        "lightgcn": 0.30,
    }

    for model, base in model_scores.items():
        for index in range(10):
            score = base + index * 0.01
            row = {
                "user_id": f"user_{index}",
                "model": model,
            }

            for k in (10, 20, 50):
                row[f"recall@{k}"] = score
                row[f"precision@{k}"] = score / 2
                row[f"hit@{k}"] = float(index % 2 == 0)
                row[f"ndcg@{k}"] = score

            rows.append(row)

    return pd.DataFrame(rows)

@pytest.fixture
def confidence_summary(confidence_test_scores):
    # Generate reproducible bootstrap confidence intervals.
    return summarize_confidence_intervals(
        confidence_test_scores,
        n_bootstrap=100,
        random_seed=42,
    )

def test_prepare_confidence_interval_data(
    confidence_summary,
):
    result = prepare_confidence_interval_data(
        confidence_summary,
        metric="ndcg",
    )

    assert len(result) == 12
    assert set(result["k"]) == {
        10, 20, 50
    }

    assert set(result["model"]) == {
        "popularity",
        "itemknn",
        "svd",
        "lightgcn",
    }

def test_missing_confidence_interval_column(
    confidence_summary,
):
    invalid = confidence_summary.drop(
        columns="ci_lower"
    )

    with pytest.raises(
        ValueError,
        match="Missing confidence interval columns",
    ):
        prepare_confidence_interval_data(
            invalid,
            metric="ndcg",
        )

def test_invalid_confidence_interval_bounds(
    confidence_summary,
):
    invalid = confidence_summary.copy()

    index = invalid.loc[
        invalid["metric"] == "ndcg"
    ].index[0]

    invalid.loc[index, "ci_lower"] = 0.9
    invalid.loc[index, "ci_upper"] = 0.1

    with pytest.raises(
        ValueError,
        match="Invalid confidence interval bounds",
    ):
        prepare_confidence_interval_data(
            invalid,
            metric="ndcg",
        )

def test_incomplete_confidence_interval_data(
    confidence_summary,
):
    invalid = confidence_summary.loc[
        confidence_summary["model"] != "lightgcn"
    ]

    with pytest.raises(
        ValueError,
        match="Incomplete or unexpected",
    ):
        prepare_confidence_interval_data(
            invalid,
            metric="ndcg",
        )


def test_plot_metric_confidence_intervals(
    confidence_summary,
    tmp_path,
):
    path = plot_metric_confidence_intervals(
        summary=confidence_summary,
        metric="ndcg",
        output_path=tmp_path / "ndcg_ci.png",
        dpi=80,
    )

    assert_valid_png(path)

def test_generate_confidence_interval_plots(
    confidence_test_scores,
    tmp_path,
):
    paths = generate_confidence_interval_plots(
        frame=confidence_test_scores,
        output_dir=tmp_path,
        n_bootstrap=100,
        random_seed=42,
        dpi=80,
    )

    assert len(paths) == 4
    assert {path.name for path in paths} == {
        "recall_confidence_intervals.png",
        "precision_confidence_intervals.png",
        "hit_confidence_intervals.png",
        "ndcg_confidence_intervals.png",
    }

    for path in paths:
        assert_valid_png(path)