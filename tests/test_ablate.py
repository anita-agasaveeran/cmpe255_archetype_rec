from pathlib import Path

import pandas as pd
import pytest
import yaml

from archetyperec import ablate as ablate_mod
from archetyperec.ablate import AblationRunner, Spec, ablate
from archetyperec.pipeline import prepare

SPEC = {
    "base_config": "configs/synthetic.yaml",
    "name": "t",
    "seeds": [0, 1],
    "synthetic": True,
    "set": {"model.epochs": 2, "model.eval_every": 1, "archetypes.k": 0},
    "variants": {
        "default": {},
        "layers_0": {"model.layers": 0},
        "min_item_users_5": {"data.min_item_users": 5},
        "archetypes_uncentered": {"archetypes.k": 3, "archetypes.center": False},
    },
}


def _write(tmp_path, spec):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


@pytest.fixture(scope="module")
def study(small_cfg, tmp_path_factory):
    prepare(small_cfg, synthetic=True)
    tmp = tmp_path_factory.mktemp("ablate")
    overrides = {"artifacts_dir": str(tmp / "artifacts"), "tensorboard_dir": str(tmp / "runs"),
                 "results_dir": str(tmp / "results"), "data.processed_dir": small_cfg.data.processed_dir}
    path = _write(tmp, SPEC)
    summary = ablate(path, overrides=overrides, verbose=False)
    return path, overrides, summary, tmp / "results" / "ablations" / "t"


def test_spec_validation(tmp_path):
    bad = {**SPEC, "variants": {"layers_0": {"model.layers": 0}}}
    with pytest.raises(ValueError, match="default"):
        Spec.load(_write(tmp_path, bad))
    bad = {**SPEC, "variants": {"default": {}, "x": {"split.seed": 3}}}
    with pytest.raises(ValueError, match="seeds and splits"):
        Spec.load(_write(tmp_path, bad))
    with pytest.raises(ValueError, match="unknown"):
        Spec.load(_write(tmp_path, {**SPEC, "seed": [1]}))


def test_dry_run_order(tmp_path):
    plan = ablate(_write(tmp_path, SPEC), dry_run=True, verbose=False)
    assert list(plan.variant) == ["default"] * 2 + ["layers_0"] * 2 + ["min_item_users_5"] * 2 + \
        ["archetypes_uncentered"] * 2
    assert list(plan.group.unique()) == ["model", "data", "archetypes"]
    assert plan.run_name.iloc[0] == "t_default_s0"


def test_ablation_summary(study):
    _, _, summary, out = study
    seeds = pd.read_csv(out / "seeds.csv")
    assert len(seeds) == 8 and (out / "summary.csv").exists()
    s = summary.set_index("variant")
    assert s.loc["default", "delta_test_ndcg@10_mean"] == pytest.approx(0)
    assert s.loc["layers_0", "group"] == "model" and s.loc["layers_0", "same_test_set"]
    assert s.loc["layers_0", "n_seeds"] == 2 and s.loc["layers_0", "test_ndcg@10_std"] >= 0
    assert s.loc["min_item_users_5", "group"] == "data" and not s.loc["min_item_users_5", "same_test_set"]
    arch = s.loc["archetypes_uncentered"]
    assert 0 < arch["arch_variance_explained_mean"] <= 1 and pd.isna(arch["test_ndcg@10_mean"])
    assert pd.isna(s.loc["default", "arch_variance_explained_mean"])


def test_same_seed_shares_the_split(study):
    path, overrides, _, _ = study
    runner = AblationRunner(Spec.load(path), overrides, verbose=False)
    default, layers_0 = runner.spec.variants[0], runner.spec.variants[1]

    def data(variant, seed):
        return runner.data(runner.config(variant, seed), variant, seed)

    assert (data(default, 0).test != data(layers_0, 0).test).nnz == 0
    assert (data(default, 0).test != data(default, 1).test).nnz > 0
    assert runner.config(layers_0, 1).split.seed == runner.config(layers_0, 1).model.seed == 1


def test_rerun_skips_finished_runs(study, monkeypatch):
    path, overrides, summary, _ = study

    def fail(*args, **kwargs):
        raise AssertionError("a finished run was trained again")

    monkeypatch.setattr(ablate_mod, "train", fail)
    again = ablate(path, overrides=overrides, verbose=False)
    pd.testing.assert_frame_equal(again, summary)


@pytest.mark.parametrize("path", ["configs/ablations.yaml", "configs/final.yaml", "configs/assoc.yaml"])
def test_shipped_specs_build_every_config(path):
    runner = AblationRunner(Spec.load(path), verbose=False)
    for variant, seed in runner.plan(seeds=[0]):
        cfg = runner.config(variant, seed)  # unknown keys would raise here
        assert cfg.run_name == runner.run_name(variant, seed)


def test_fold_in_on_an_ablation_run_uses_its_split(study):
    from archetyperec.pipeline import evaluate_fold_in

    _, overrides, _, out = study
    seeds = pd.read_csv(out / "seeds.csv").set_index(["variant", "seed"])
    run_dir = Path(overrides["artifacts_dir"]) / "ablations" / "t" / "t_default_s1"
    table = evaluate_fold_in(run_dir, {"fold_in.eval_n_input": ["all"], "results_dir": str(out)}, verbose=False)
    learned = table[table.method == "learned"].iloc[0]
    # The learned vectors, ranked on seed 1's split, give back the run's own test numbers.
    assert learned["ndcg@10"] == pytest.approx(seeds.loc[("default", 1), "test_ndcg@10"], abs=1e-6)


def test_load_processed_resplit_matches_prepare(study, small_cfg):
    from dataclasses import replace

    from archetyperec.data.dataset import load_processed

    saved = load_processed(small_cfg.data.processed_dir)
    again = load_processed(small_cfg.data.processed_dir, small_cfg.split)
    assert (saved.test != again.test).nnz == 0 and (saved.train != again.train).nnz == 0
    other = load_processed(small_cfg.data.processed_dir, replace(small_cfg.split, seed=small_cfg.split.seed + 1))
    assert (saved.test != other.test).nnz > 0
