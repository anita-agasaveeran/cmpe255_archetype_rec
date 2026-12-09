from dataclasses import replace

import pandas as pd
import pytest
import yaml

optuna = pytest.importorskip("optuna")

from archetyperec import tune as tune_mod  # noqa: E402
from archetyperec.ablate import Spec  # noqa: E402
from archetyperec.data.dataset import load_processed  # noqa: E402
from archetyperec.pipeline import prepare  # noqa: E402
from archetyperec.tune import SPACES, Tuner, tune  # noqa: E402


@pytest.fixture(scope="module")
def setup(small_cfg, tmp_path_factory, monkeypatch_module):
    prepare(small_cfg, synthetic=True)
    tmp = tmp_path_factory.mktemp("tune")
    overrides = {"artifacts_dir": str(tmp / "artifacts"), "tensorboard_dir": str(tmp / "runs"),
                 "results_dir": str(tmp / "results"), "data.processed_dir": small_cfg.data.processed_dir,
                 "model.epochs": 4, "model.eval_every": 1}

    # Tuning must never read the test split: hand it data without one.
    def no_test(path):
        return replace(load_processed(path), test=None)

    monkeypatch_module.setattr(tune_mod, "load_processed", no_test)
    return tmp, overrides


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_svd_grid_resumes(setup):
    tmp, overrides = setup
    table = tune("configs/synthetic.yaml", "svd", trials=3, overrides=overrides, verbose=False)
    assert len(table) == 3 and (table.state == "COMPLETE").all()
    assert table["model.svd_dim"].nunique() == 3  # grid: no value tried twice
    assert {"val_ndcg@10", "seconds"} <= set(table.columns)

    again = tune("configs/synthetic.yaml", "svd", trials=3, overrides=overrides, verbose=False)
    assert len(again) == 3  # finished trials are not run again
    more = tune("configs/synthetic.yaml", "svd", trials=5, overrides=overrides, verbose=False)
    assert len(more) == 5

    out = tmp / "results" / "tuning" / "svd_synthetic"
    best = yaml.safe_load((out / "best.yaml").read_text())
    assert set(best["set"]) == {"model.svd_dim"}
    assert best["val_ndcg@10"] == pytest.approx(more.value.max())
    hist = pd.read_csv(out / "history.csv")
    assert hist.best_so_far.is_monotonic_increasing


def test_resume_with_other_settings_is_refused(setup):
    _, overrides = setup
    tune("configs/synthetic.yaml", "itemknn", trials=1, overrides=overrides, verbose=False)
    with pytest.raises(ValueError, match="other settings"):
        tune("configs/synthetic.yaml", "itemknn", trials=2, overrides={**overrides, "data.min_item_users": 5},
             verbose=False)
    with pytest.raises(ValueError, match="are tuned"):
        Tuner("configs/synthetic.yaml", "itemknn", {**overrides, "model.knn_neighbors": 50})


def test_lightgcn_study(setup):
    tmp, overrides = setup
    table = tune("configs/synthetic.yaml", "lightgcn", trials=6, overrides=overrides, verbose=False)
    assert len(table) == 6 and set(table.state) <= {"COMPLETE", "PRUNED"}
    assert set(SPACES["lightgcn"]) <= set(table.columns)
    out = tmp / "results" / "tuning" / "lightgcn_synthetic"
    inter = pd.read_csv(out / "intermediate.csv")
    assert set(inter.epoch) == {1, 2, 3, 4}  # reported at every evaluation epoch
    assert (out / "importance.csv").exists()
    assert any((tmp / "runs" / "tuning" / "lightgcn_synthetic").rglob("events.out.tfevents.*"))

    spec = Spec.load(out / "confirm.yaml")  # a valid ablation spec
    assert [v.name for v in spec.variants] == ["default", "tuned"]
    assert set(spec.variants[1].overrides) == set(SPACES["lightgcn"])
    assert spec.base_set["model.name"] == "lightgcn"
    assert "results_dir" not in spec.base_set


def test_trial_is_pruned_when_the_pruner_says_so(setup, monkeypatch):
    _, overrides = setup
    tuner = Tuner("configs/synthetic.yaml", "lightgcn", overrides, study_name="prune", verbose=False)
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    monkeypatch.setattr(trial, "should_prune", lambda: True)
    with pytest.raises(optuna.TrialPruned):
        tuner.objective(trial)
    assert trial.user_attrs["epochs_run"] == 1 and trial.user_attrs["seconds"] >= 0
