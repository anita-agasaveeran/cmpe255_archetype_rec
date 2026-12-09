# Automated tests for Part C experimental results.

import json
import numpy as np
import pandas as pd
import pytest

from archetyperec.evaluation.experimental_results import (
    load_csv,
    require_columns,
    validate_integer_values,
    validate_metric_values,
    prepare_tuning_trials,
    summarize_tuning_trials,
    load_tuning_trials,
    prepare_parameter_importance,
    parse_overrides,
    validate_ablation_seeds,
    load_ablation_seeds,
    summarize_seed_coverage,
    summarize_ablation_metrics,
    prepare_ablation_plot_data,
    summarize_archetype_experiments,
)

from scripts.generate_experimental_results import (
    parse_arguments,
    validate_output_files,
    generate_tuning_results,
    generate_ablation_results,
    main,
)

# ============================================================
# TEST FIXTURES
# ============================================================
@pytest.fixture
def tuning_trials():
    return pd.DataFrame({
        "number": [0, 1, 2, 3, 4],
        "state": [
            "COMPLETE",
            "PRUNED",
            "COMPLETE",
            "FAIL",
            "COMPLETE",
        ],
        "value": [
            0.20,
            0.90,
            0.25,
            np.nan,
            0.23,
        ],
        "model.lr": [
            0.001,
            0.005,
            0.010,
            0.020,
            0.003,
        ],
        "model.layers": [1, 2, 3, 4, 2],
        "model.reg": [
            0.0001,
            0.001,
            0.003,
            0.005,
            0.002,
        ],
    })


@pytest.fixture
def parameter_importance():

    return pd.DataFrame({
        "param": [
            "model.lr",
            "model.reg",
            "model.layers",
        ],
        "importance": [0.25, 0.55, 0.20],
    })


@pytest.fixture
def ablation_seeds():

    variants = [
        (
            "default",
            "model",
            {},
            [0.30, 0.31, 0.32],
        ),
        (
            "layers_2",
            "model",
            {"model.layers": 2},
            [0.32, 0.33, 0.34],
        ),
        (
            "layers_4",
            "model",
            {"model.layers": 4},
            [0.29, 0.30, 0.31],
        ),
        (
            "reg_1e-3",
            "model",
            {"model.reg": 0.001},
            [0.33, 0.34, 0.35],
        ),
        (
            "outliers_off",
            "data",
            {"data.outliers.enabled": False},
            [0.35, 0.36, 0.37],
        ),
    ]

    rows = []

    for variant, group, overrides, scores in variants:

        for seed, score in enumerate(scores):

            rows.append({
                "variant": variant,
                "group": group,
                "seed": seed,
                "overrides": json.dumps(overrides),
                "test_ndcg@20": score,
                "val_ndcg@20": score - 0.05,
                "train_seconds": 10 + seed,
            })

    for seed in range(3):

        rows.append({
            "variant": "archetypes_centered",
            "group": "archetypes",
            "seed": seed,
            "overrides": json.dumps({
                "archetypes.k": 5,
                "archetypes.center": True,
            }),
            "test_ndcg@20": np.nan,
            "arch_variance_explained": (
                0.80 + seed * 0.01
            ),
        })

        rows.append({
            "variant": "archetypes_uncentered",
            "group": "archetypes",
            "seed": seed,
            "overrides": json.dumps({
                "archetypes.k": 5,
                "archetypes.center": False,
            }),
            "test_ndcg@20": np.nan,
            "arch_variance_explained": (
                0.75 + seed * 0.01
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# CSV LOADING TESTS
# ============================================================

def test_load_csv(tmp_path):

    path = tmp_path / "results.csv"

    pd.DataFrame({
        "value": [0.25, 0.30]
    }).to_csv(path, index=False)

    result = load_csv(path)

    assert len(result) == 2


def test_missing_csv(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_csv(tmp_path / "missing.csv")


def test_empty_csv(tmp_path):

    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(ValueError):

        load_csv(path)


def test_header_only_csv(tmp_path):

    path = tmp_path / "empty.csv"
    path.write_text("number,value\n")

    with pytest.raises(ValueError):

        load_csv(path)


def test_missing_required_columns():

    frame = pd.DataFrame({"a": [1]})

    with pytest.raises(ValueError):

        require_columns(frame, ["a", "b"])


# ============================================================
# VALUE VALIDATION TESTS
# ============================================================

@pytest.mark.parametrize(
    "value",
    [-1, 1.5, np.nan, np.inf, "invalid"],
)
def test_invalid_integer_values(value):

    with pytest.raises(ValueError):

        validate_integer_values(
            pd.Series([value]),
            "seed",
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, np.nan, np.inf, "invalid"],
)
def test_invalid_metric_values(value):

    with pytest.raises(ValueError):

        validate_metric_values(
            pd.Series([value]),
            "ndcg",
        )


def test_valid_integer_values():

    result = validate_integer_values(
        pd.Series(["0", "1", "2"]),
        "seed",
    )

    assert result.tolist() == [0, 1, 2]


def test_valid_metric_boundaries():

    result = validate_metric_values(
        pd.Series([0.0, 0.5, 1.0]),
        "ndcg",
    )

    assert result.tolist() == [0.0, 0.5, 1.0]


# ============================================================
# TUNING TESTS
# ============================================================

def test_prepare_tuning_trials(tuning_trials):

    result = prepare_tuning_trials(
        tuning_trials
    )

    assert len(result) == 3

    assert result["trial"].tolist() == [
        0, 2, 4
    ]

    assert result["state"].eq(
        "COMPLETE"
    ).all()

    assert "lr" in result.columns
    assert "reg" in result.columns
    assert "layers" in result.columns

    assert "model.lr" not in result.columns

    assert result["val_ndcg@20"].max() == (
        pytest.approx(0.25)
    )


def test_tuning_best_so_far(tuning_trials):

    result = prepare_tuning_trials(
        tuning_trials
    )

    assert result["best_so_far"].tolist() == (
        pytest.approx([0.20, 0.25, 0.25])
    )


def test_tuning_summary(tuning_trials):

    result = summarize_tuning_trials(
        tuning_trials
    )

    assert result["total_trials"] == 5
    assert result["completed_trials"] == 3
    assert result["pruned_trials"] == 1
    assert result["failed_trials"] == 1
    assert result["best_trial"] == 2

    assert result["best_validation_score"] == (
        pytest.approx(0.25)
    )


def test_tuning_input_not_modified(tuning_trials):

    original = tuning_trials.copy(deep=True)

    prepare_tuning_trials(tuning_trials)

    pd.testing.assert_frame_equal(
        tuning_trials,
        original,
    )


def test_tuning_duplicate_trials(tuning_trials):

    tuning_trials.loc[1, "number"] = 0

    with pytest.raises(ValueError):

        prepare_tuning_trials(tuning_trials)


def test_tuning_unknown_state(tuning_trials):

    tuning_trials.loc[0, "state"] = "UNKNOWN"

    with pytest.raises(ValueError):

        prepare_tuning_trials(tuning_trials)


def test_tuning_no_completed_trials(tuning_trials):

    tuning_trials["state"] = "PRUNED"

    with pytest.raises(ValueError):

        prepare_tuning_trials(tuning_trials)


def test_tuning_invalid_completed_score(tuning_trials):

    tuning_trials.loc[0, "value"] = 1.5

    with pytest.raises(ValueError):

        prepare_tuning_trials(tuning_trials)


def test_tuning_custom_metric(tuning_trials):

    result = prepare_tuning_trials(
        tuning_trials,
        metric="recall@10",
    )

    assert "val_recall@10" in result.columns


def test_tuning_part_b_named_metrics(tuning_trials):

    # Part B's trials.csv also has the metrics by name;
    # val_ndcg@20 equals Optuna's value.

    trials = tuning_trials.copy()
    trials["val_ndcg@20"] = trials["value"]
    trials["val_recall@10"] = [
        0.40, 0.10, 0.30, np.nan, 0.50,
    ]

    result = prepare_tuning_trials(trials)

    assert result["val_ndcg@20"].tolist() == (
        pytest.approx([0.20, 0.25, 0.23])
    )
    assert result["objective"].tolist() == (
        pytest.approx([0.20, 0.25, 0.23])
    )

    recall = prepare_tuning_trials(
        trials,
        metric="recall@10",
    )

    # The named column is used, not the objective.

    assert recall["best_so_far"].tolist() == (
        pytest.approx([0.40, 0.40, 0.50])
    )

    summary = summarize_tuning_trials(
        trials,
        metric="recall@10",
    )

    assert summary["best_trial"] == 4


def test_load_tuning_trials(tuning_trials, tmp_path):

    path = tmp_path / "trials.csv"

    tuning_trials.to_csv(
        path,
        index=False,
    )

    result = load_tuning_trials(path)

    assert len(result) == 3


# ============================================================
# PARAMETER IMPORTANCE TESTS
# ============================================================

def test_parameter_importance(parameter_importance):

    result = prepare_parameter_importance(
        parameter_importance
    )

    assert result["param"].tolist() == [
        "reg",
        "lr",
        "layers",
    ]

    assert result["importance"].sum() == (
        pytest.approx(1.0)
    )


def test_importance_invalid_total(parameter_importance):

    parameter_importance["importance"] = 0.1

    with pytest.raises(ValueError):

        prepare_parameter_importance(
            parameter_importance
        )


def test_importance_duplicate_names(parameter_importance):

    parameter_importance.loc[1, "param"] = "lr"

    with pytest.raises(ValueError):

        prepare_parameter_importance(
            parameter_importance
        )


def test_importance_missing_name(parameter_importance):

    parameter_importance.loc[0, "param"] = None

    with pytest.raises(ValueError):

        prepare_parameter_importance(
            parameter_importance
        )


def test_importance_invalid_value(parameter_importance):

    parameter_importance.loc[0, "importance"] = -0.1

    with pytest.raises(ValueError):

        prepare_parameter_importance(
            parameter_importance
        )


# ============================================================
# CONFIGURATION OVERRIDE TESTS
# ============================================================

def test_parse_overrides():

    result = parse_overrides(
        '{"model.layers": 2}'
    )

    assert result == {"model.layers": 2}


def test_parse_dictionary_overrides():

    assert parse_overrides(
        {"model.layers": 2}
    ) == {"model.layers": 2}


@pytest.mark.parametrize(
    "value",
    ["invalid", "[]", "null", "42"],
)
def test_invalid_overrides(value):

    with pytest.raises(ValueError):

        parse_overrides(value)


# ============================================================
# ABLATION VALIDATION TESTS
# ============================================================

def test_validate_ablation_seeds(ablation_seeds):

    result = validate_ablation_seeds(
        ablation_seeds
    )

    assert len(result) == 21

    assert result["variant"].nunique() == 7

    assert "parsed_overrides" in result.columns


def test_ablation_duplicate_seed(ablation_seeds):

    data = pd.concat(
        [
            ablation_seeds,
            ablation_seeds.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        validate_ablation_seeds(data)


def test_ablation_missing_default(ablation_seeds):

    data = ablation_seeds.loc[
        ablation_seeds["variant"] != "default"
    ]

    with pytest.raises(ValueError):

        validate_ablation_seeds(data)


def test_ablation_unknown_group(ablation_seeds):

    ablation_seeds.loc[0, "group"] = "unknown"

    with pytest.raises(ValueError):

        validate_ablation_seeds(ablation_seeds)


def test_ablation_inconsistent_overrides(ablation_seeds):

    index = ablation_seeds.index[
        ablation_seeds["variant"] == "layers_2"
    ][0]

    ablation_seeds.loc[index, "overrides"] = (
        '{"model.layers": 9}'
    )

    with pytest.raises(ValueError):

        validate_ablation_seeds(ablation_seeds)


def test_ablation_default_overrides(ablation_seeds):

    ablation_seeds.loc[
        ablation_seeds["variant"] == "default",
        "overrides",
    ] = '{"model.layers": 3}'

    with pytest.raises(ValueError):

        validate_ablation_seeds(ablation_seeds)


def test_load_ablation_seeds(ablation_seeds, tmp_path):

    path = tmp_path / "seeds.csv"

    ablation_seeds.to_csv(
        path,
        index=False,
    )

    result = load_ablation_seeds(path)

    assert len(result) == 21


# ============================================================
# EXPERIMENTAL SEED COVERAGE TESTS
# ============================================================

def test_complete_seed_coverage(ablation_seeds):

    result = summarize_seed_coverage(
        ablation_seeds
    )

    assert len(result) == 7
    assert result["complete"].all()
    assert result["n_seeds"].eq(3).all()


def test_missing_seed_coverage(ablation_seeds):

    data = ablation_seeds.loc[
        ~(
            ablation_seeds["variant"].eq("layers_2")
            & ablation_seeds["seed"].eq(2)
        )
    ]

    result = summarize_seed_coverage(data)

    row = result.loc[
        result["variant"] == "layers_2"
    ].iloc[0]

    assert not row["complete"]
    assert row["missing_seeds"] == "2"


def test_unexpected_seed_coverage(ablation_seeds):

    index = ablation_seeds.index[
        ablation_seeds["variant"] == "layers_2"
    ][0]

    ablation_seeds.loc[index, "seed"] = 9

    result = summarize_seed_coverage(
        ablation_seeds
    )

    row = result.loc[
        result["variant"] == "layers_2"
    ].iloc[0]

    assert not row["complete"]
    assert row["unexpected_seeds"] == "9"


# ============================================================
# ABLATION METRIC TESTS
# ============================================================

def test_ablation_metric_summary(ablation_seeds):

    result = summarize_ablation_metrics(
        ablation_seeds
    )

    assert len(result) == 5

    baseline = result.loc[
        result["variant"] == "default"
    ].iloc[0]

    assert baseline["mean"] == pytest.approx(0.31)
    assert baseline["std"] == pytest.approx(0.01)
    assert baseline["delta_mean"] == pytest.approx(0)


def test_positive_paired_difference(ablation_seeds):

    result = summarize_ablation_metrics(
        ablation_seeds
    )

    row = result.loc[
        result["variant"] == "layers_2"
    ].iloc[0]

    assert row["delta_mean"] == pytest.approx(0.02)
    assert row["n_paired_seeds"] == 3
    assert row["same_test_set"]


def test_negative_paired_difference(ablation_seeds):

    result = summarize_ablation_metrics(
        ablation_seeds
    )

    row = result.loc[
        result["variant"] == "layers_4"
    ].iloc[0]

    assert row["delta_mean"] == pytest.approx(-0.01)


def test_data_experiments_not_paired(ablation_seeds):

    result = summarize_ablation_metrics(
        ablation_seeds
    )

    row = result.loc[
        result["variant"] == "outliers_off"
    ].iloc[0]

    assert not row["same_test_set"]
    assert row["n_paired_seeds"] == 0
    assert np.isnan(row["delta_mean"])
    assert np.isnan(row["delta_std"])


def test_archetype_variants_excluded_from_ranking(
    ablation_seeds,
):

    result = summarize_ablation_metrics(
        ablation_seeds
    )

    assert not result["group"].eq(
        "archetypes"
    ).any()


def test_incomplete_ablation_rejected(ablation_seeds):

    data = ablation_seeds.loc[
        ~(
            ablation_seeds["variant"].eq("layers_2")
            & ablation_seeds["seed"].eq(2)
        )
    ]

    with pytest.raises(ValueError):

        summarize_ablation_metrics(data)


def test_incomplete_ablation_allowed(ablation_seeds):

    data = ablation_seeds.loc[
        ~(
            ablation_seeds["variant"].eq("layers_2")
            & ablation_seeds["seed"].eq(2)
        )
    ]

    result = summarize_ablation_metrics(
        data,
        require_complete=False,
    )

    row = result.loc[
        result["variant"] == "layers_2"
    ].iloc[0]

    assert row["n_seeds"] == 2
    assert row["n_paired_seeds"] == 2


def test_invalid_ablation_metric(ablation_seeds):

    ablation_seeds.loc[0, "test_ndcg@20"] = 1.5

    with pytest.raises(ValueError):

        summarize_ablation_metrics(ablation_seeds)


# ============================================================
# PLOTTING DATA TESTS
# ============================================================

def test_prepare_ablation_plot_data(ablation_seeds):

    summary = summarize_ablation_metrics(
        ablation_seeds
    )

    result = prepare_ablation_plot_data(
        summary
    )

    assert set(result["experiment"]) == {
        "layers",
        "reg",
    }

    assert "test_ndcg@20" in result.columns

    assert len(result) == 5


def test_ablation_plot_default_settings(ablation_seeds):

    summary = summarize_ablation_metrics(
        ablation_seeds
    )

    result = prepare_ablation_plot_data(
        summary
    )

    defaults = result.loc[
        result["setting"] == "Default"
    ]

    assert len(defaults) == 2

    assert defaults["test_ndcg@20"].tolist() == (
        pytest.approx([0.31, 0.31])
    )


def test_archetype_experiment_summary(ablation_seeds):

    result = summarize_archetype_experiments(
        ablation_seeds
    )

    assert len(result) == 2

    assert result["n_seeds"].eq(3).all()

    centered = result.loc[
        result["variant"] == "archetypes_centered"
    ].iloc[0]

    assert centered["mean"] == pytest.approx(0.81)


def test_no_archetype_experiments(ablation_seeds):
    data = ablation_seeds.loc[
        ablation_seeds["group"] != "archetypes"
    ]

    result = summarize_archetype_experiments(
        data
    )

    assert result.empty

# ============================================================
# VISUALIZATION SCRIPT TESTS
# ============================================================
def test_generate_tuning_results(
    tuning_trials,
    parameter_importance,
    tmp_path,
):

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"

    input_dir.mkdir()

    tuning_trials.to_csv(
        input_dir / "trials.csv",
        index=False,
    )

    parameter_importance.to_csv(
        input_dir / "importance.csv",
        index=False,
    )

    paths = generate_tuning_results(
        input_dir,
        output_dir,
        dpi=72,
    )

    assert len(paths) == 9

    assert all(
        path.is_file() and path.stat().st_size > 0
        for path in paths
    )

    best = pd.read_csv(
        output_dir / "best_tuning_trial.csv"
    )

    assert best["trial"].iloc[0] == 2


def test_tuning_without_importance(
    tuning_trials,
    tmp_path,
):

    input_dir = tmp_path / "input"
    input_dir.mkdir()

    tuning_trials.to_csv(
        input_dir / "trials.csv",
        index=False,
    )

    paths = generate_tuning_results(
        input_dir,
        tmp_path / "output",
        dpi=72,
    )

    assert len(paths) == 7


def test_generate_ablation_results(
    ablation_seeds,
    tmp_path,
):

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"

    input_dir.mkdir()

    ablation_seeds.to_csv(
        input_dir / "seeds.csv",
        index=False,
    )

    paths = generate_ablation_results(
        input_dir,
        output_dir,
        dpi=72,
    )

    assert len(paths) == 11

    assert all(
        path.is_file() and path.stat().st_size > 0
        for path in paths
    )

    assert (
        output_dir / "paired_differences.png"
    ).is_file()

    assert (
        output_dir / "preprocessing_comparison.png"
    ).is_file()

    assert (
        output_dir
        / "archetype_experiment_arch_variance_explained.png"
    ).is_file()


def test_missing_experimental_input(tmp_path):

    with pytest.raises(FileNotFoundError):

        generate_ablation_results(
            tmp_path / "missing",
            tmp_path / "output",
            dpi=72,
        )

def test_missing_output_file(tmp_path):
    with pytest.raises(ValueError):
        validate_output_files([
            tmp_path / "missing.png"
        ])

def test_empty_output_file(tmp_path):
    path = tmp_path / "empty.png"
    path.touch()

    with pytest.raises(ValueError):
        validate_output_files([path])

# ============================================================
# COMMAND-LINE AND PIPELINE TESTS
# ============================================================
@pytest.fixture
def central_experimental_inputs(
    tmp_path,
    tuning_trials,
    parameter_importance,
    ablation_seeds,
):
    from argparse import Namespace

    ablation_dir = tmp_path / "ablation_inputs"
    tuning_dir = tmp_path / "tuning_inputs"
    output_dir = tmp_path / "experimental_outputs"

    ablation_dir.mkdir()
    tuning_dir.mkdir()

    ablation_seeds.to_csv(
        ablation_dir / "seeds.csv",
        index=False,
    )

    tuning_trials.to_csv(
        tuning_dir / "trials.csv",
        index=False,
    )

    parameter_importance.to_csv(
        tuning_dir / "importance.csv",
        index=False,
    )

    return Namespace(
        ablation_dir=ablation_dir,
        tuning_dir=tuning_dir,
        experimental_output_dir=output_dir,
        experimental_seeds=[0, 1, 2],
        allow_incomplete_experiments=False,
    )

@pytest.fixture
def central_experimental_config():
    return {
        "evaluation": {
            "primary_metric": "ndcg@20",
        },
        "visualization": {
            "dpi": 72,
        },
    }

def test_central_experimental_stage_pending(
    central_experimental_config,
):
    from argparse import Namespace
    from scripts.generate_part_c_results import (
        run_experimental_stage,
    )

    args = Namespace(
        ablation_dir=None,
        tuning_dir=None,
    )

    result = run_experimental_stage(
        args,
        central_experimental_config,
    )

    assert result["status"] == "pending"
    assert result["seconds"] == 0
    assert result["reason"] == (
        "Experimental inputs not supplied."
    )

def test_central_experimental_input_validation(
    central_experimental_inputs,
):
    from scripts.generate_part_c_results import (
        validate_experimental_inputs,
    )

    validate_experimental_inputs(
        central_experimental_inputs
    )

def test_central_experimental_missing_directory(
    central_experimental_inputs,
    tmp_path,
):
    from scripts.generate_part_c_results import (
        validate_experimental_inputs,
    )

    central_experimental_inputs.ablation_dir = (
        tmp_path / "missing"
    )

    with pytest.raises(FileNotFoundError):
        validate_experimental_inputs(
            central_experimental_inputs
        )

def test_central_experimental_missing_csv(
    central_experimental_inputs,
):
    from scripts.generate_part_c_results import (
        validate_experimental_inputs,
    )

    path = (
        central_experimental_inputs.tuning_dir
        / "trials.csv"
    )

    path.unlink()
    with pytest.raises(FileNotFoundError):
        validate_experimental_inputs(
            central_experimental_inputs
        )
def test_central_experimental_overlap_protection(
    central_experimental_inputs,
):
    from scripts.generate_part_c_results import (
        validate_experimental_inputs,
    )

    central_experimental_inputs.experimental_output_dir = (
        central_experimental_inputs.ablation_dir
        / "generated"
    )

    with pytest.raises(
        ValueError,
        match="overlap",
    ):

        validate_experimental_inputs(
            central_experimental_inputs
        )
def test_central_experimental_stale_output_protection(
    central_experimental_inputs,
):
    from scripts.generate_part_c_results import (
        validate_experimental_inputs,
    )

    output_dir = (
        central_experimental_inputs.experimental_output_dir
    )

    output_dir.mkdir()
    existing_file = output_dir / "existing.csv"
    existing_file.write_text("existing results")

    with pytest.raises(
        ValueError,
        match="must be empty",
    ):

        validate_experimental_inputs(
            central_experimental_inputs
        )

    assert existing_file.read_text() == (
        "existing results"
    )

def test_central_experimental_single_directory(
    central_experimental_inputs,
    central_experimental_config,
):
    from scripts.generate_part_c_results import (
        run_experimental_stage,
    )

    central_experimental_inputs.tuning_dir = None
    with pytest.raises(
        ValueError,
        match="requires both",
    ):

        run_experimental_stage(
            central_experimental_inputs,
            central_experimental_config,
        )
def test_central_experimental_success(
    central_experimental_inputs,
    central_experimental_config,
):
    import json
    from scripts.generate_part_c_results import (
        run_experimental_stage,
    )

    args = central_experimental_inputs
    source_files = [
        args.ablation_dir / "seeds.csv",
        args.tuning_dir / "trials.csv",
        args.tuning_dir / "importance.csv",
    ]

    original_contents = {
        path: path.read_bytes()
        for path in source_files
    }

    result = run_experimental_stage(
        args,
        central_experimental_config,
    )

    assert result["status"] == "completed"
    assert result["png_files"] > 0
    assert result["csv_files"] > 0

    summary_path = (
        args.experimental_output_dir
        / "experimental_summary.json"
    )

    assert summary_path.is_file()
    with summary_path.open() as file:
        summary = json.load(file)

    assert summary["generated_files"]
    for filename in summary["generated_files"]:
        path = (
            args.experimental_output_dir
            / filename
        )

        assert path.is_file()
        assert path.stat().st_size > 0

    # Confirm original experimental inputs were preserved.
    for path, contents in original_contents.items():
        assert path.read_bytes() == contents

def test_central_experimental_partial_status(
    central_experimental_inputs,
    central_experimental_config,
):
    from scripts.generate_part_c_results import (
        run_experimental_stage,
    )

    args = central_experimental_inputs
    args.allow_incomplete_experiments = True
    result = run_experimental_stage(
        args,
        central_experimental_config,
    )

    assert result["status"] == "partial"
    assert result["png_files"] > 0
    assert result["csv_files"] > 0

# ============================================================
# RESTORED EXPERIMENTAL CLI AND PIPELINE TESTS
# ============================================================
def test_cli_requires_input(monkeypatch, tmp_path):
    import sys
    from scripts.generate_experimental_results import (
        parse_arguments,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_experimental_results.py",
            "--output-dir",
            str(tmp_path / "outputs"),
        ],
    )

    with pytest.raises(SystemExit) as error:
        parse_arguments()

    assert error.value.code == 2

def test_cli_invalid_dpi(monkeypatch, tmp_path):
    import sys
    from scripts.generate_experimental_results import (
        parse_arguments,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_experimental_results.py",
            "--ablation-dir",
            str(tmp_path / "ablations"),
            "--tuning-dir",
            str(tmp_path / "tuning"),
            "--output-dir",
            str(tmp_path / "outputs"),
            "--dpi",
            "0",
        ],
    )

    with pytest.raises(SystemExit) as error:
        parse_arguments()

    assert error.value.code == 2

def test_cli_duplicate_seeds(monkeypatch, tmp_path):
    import sys
    from scripts.generate_experimental_results import (
        parse_arguments,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_experimental_results.py",
            "--ablation-dir",
            str(tmp_path / "ablations"),
            "--tuning-dir",
            str(tmp_path / "tuning"),
            "--output-dir",
            str(tmp_path / "outputs"),
            "--seeds",
            "0",
            "1",
            "1",
        ],
    )

    with pytest.raises(SystemExit) as error:
        parse_arguments()

    assert error.value.code == 2

def test_output_directory_protection(
    monkeypatch,
    central_experimental_inputs,
):

    import sys
    from scripts.generate_experimental_results import (
        main,
    )

    args = central_experimental_inputs
    source_path = args.ablation_dir / "seeds.csv"
    original_contents = source_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_experimental_results.py",
            "--ablation-dir",
            str(args.ablation_dir),
            "--tuning-dir",
            str(args.tuning_dir),
            "--output-dir",
            str(args.ablation_dir),
        ],
    )

    with pytest.raises(ValueError):
        main()

    assert source_path.read_bytes() == original_contents

def test_experimental_pipeline(
    monkeypatch,
    central_experimental_inputs,
):

    import json
    import sys
    from scripts.generate_experimental_results import (
        main,
    )

    args = central_experimental_inputs
    source_files = [
        args.ablation_dir / "seeds.csv",
        args.tuning_dir / "trials.csv",
        args.tuning_dir / "importance.csv",
    ]

    original_contents = {
        path: path.read_bytes()
        for path in source_files
    }

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_experimental_results.py",
            "--ablation-dir",
            str(args.ablation_dir),
            "--tuning-dir",
            str(args.tuning_dir),
            "--output-dir",
            str(args.experimental_output_dir),
            "--metric",
            "ndcg@20",
            "--seeds",
            "0",
            "1",
            "2",
            "--dpi",
            "72",
        ],
    )

    main()
    output_dir = args.experimental_output_dir
    summary_path = (
        output_dir / "experimental_summary.json"
    )

    assert summary_path.is_file()
    with summary_path.open() as file:
        summary = json.load(file)

    assert summary["metric"] == "ndcg@20"
    assert summary["png_files"] > 0
    assert summary["csv_files"] > 0
    assert summary["generated_files"]

    png_files = list(output_dir.rglob("*.png"))
    csv_files = list(output_dir.rglob("*.csv"))

    assert len(png_files) == summary["png_files"]
    assert len(csv_files) == summary["csv_files"]

    for path in png_files + csv_files:
        assert path.stat().st_size > 0

    for path, contents in original_contents.items():
        assert path.read_bytes() == contents