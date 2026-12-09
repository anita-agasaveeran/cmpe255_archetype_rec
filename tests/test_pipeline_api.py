from fastapi.testclient import TestClient

from archetyperec.pipeline import prepare, train
from archetyperec.serving.api import create_app


def test_end_to_end(small_cfg):
    report = prepare(small_cfg, synthetic=True)
    assert report["k_core"]["users"] > 100 and report["outliers_removed"] > 0
    res = train(small_cfg)
    assert res["test"]["ndcg@10"] > 0
    assert res["archetypes"]["k"] == 3

    client = TestClient(create_app(res["run_dir"]))
    assert client.get("/health").json()["status"] == "ok"
    arch = client.get("/archetypes").json()["archetypes"]
    assert len(arch) == 3

    user = client.app.state.model.user_ids[0]
    recs = client.get(f"/users/{user}/recommendations", params={"k": 5}).json()["items"]
    assert len(recs) == 5
    weights = client.get(f"/users/{user}/archetypes").json()["weights"]
    assert abs(sum(w["weight"] for w in weights) - 1) < 1e-4

    remixed = client.post(f"/users/{user}/remix", json={"weights": [1, 0, 0], "k": 5})
    assert remixed.status_code == 200 and len(remixed.json()["items"]) == 5
    assert client.post(f"/users/{user}/remix", json={"weights": [1, 0]}).status_code == 422
    assert client.get("/users/nobody/recommendations").status_code == 404
    explained = client.get(f"/users/{user}/recommendations", params={"k": 5, "explain": True}).json()["items"]
    assert [d["item_id"] for d in explained] == [d["item_id"] for d in recs] and "explanation" not in recs[0]
    assert len(explained[0]["explanation"]["archetypes"]) == 3
    remix_explained = client.post(f"/users/{user}/remix", json={"weights": [1, 0, 0], "k": 5, "explain": True})
    assert "explanation" in remix_explained.json()["items"][0]

    item = recs[0]["item_id"]
    assert len(client.get(f"/items/{item}/similar", params={"k": 3}).json()["items"]) == 3


def test_tensorboard_never_imports_tensorflow(tmp_path):
    """TensorBoard logging must work without loading TensorFlow, even when it is installed."""
    import subprocess
    import sys
    import textwrap

    fake = tmp_path / "fake_site" / "tensorflow"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise RuntimeError('tensorflow was imported')\n")
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(fake.parent)!r})
        from archetyperec.config import Config
        from archetyperec.pipeline import _tensorboard
        w = _tensorboard(Config(run_name="tb", tensorboard_dir={str(tmp_path / 'runs')!r}))
        w.add_scalar("x", 1.0, 0)
        w.close()
        assert "tensorflow" not in sys.modules
        print("ok")
    """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert any((tmp_path / "runs" / "tb").iterdir()), "no event file written"


def test_refit_archetypes_without_retraining(small_cfg):
    import json
    from dataclasses import replace

    import numpy as np
    import pytest

    from archetyperec.pipeline import refit_archetypes
    from archetyperec.serving.artifacts import ServingModel

    prepare(small_cfg, synthetic=True)
    run_dir = train(replace(small_cfg, run_name="refit"))["run_dir"]
    before = (np.load(f"{run_dir}/archetypes.npz")["A"].shape[0])
    assert before == 3

    table = refit_archetypes(run_dir, [2, 4], verbose=False)
    assert list(table.k) == [2, 4]
    assert table.variance_explained.is_monotonic_increasing
    assert table.max_score_corr.between(-1, 1).all()
    assert np.load(f"{run_dir}/archetypes.npz")["A"].shape[0] == 3  # a sweep leaves the run alone

    with pytest.raises(ValueError):
        refit_archetypes(run_dir, [2, 4], save=True, verbose=False)
    with pytest.raises(ValueError):
        refit_archetypes(run_dir, [2], overrides={"model.dim": 8}, verbose=False)

    table = refit_archetypes(run_dir, [2], save=True, verbose=False)
    assert sorted(table.k) == [2, 4]  # summary.csv keeps earlier K values
    m = ServingModel.load(run_dir)
    assert m.archetypes.k == 2 and len(m.archetypes.descriptions) == 2
    assert json.loads(open(f"{run_dir}/metrics.json").read())["archetypes"]["k"] == 2
    user = m.user_ids[0]
    assert len(m.remix(user, [0, 1], 5)) == 5
    assert (np.load(f"{run_dir}/archetype_sweep/backup_k3.npz")["A"].shape[0]) == 3


def test_train_writes_results(small_cfg):
    from dataclasses import replace
    from pathlib import Path

    import pandas as pd
    import pytest

    prepare(small_cfg, synthetic=True)
    cfg = replace(small_cfg, run_name="results_check")
    res = train(cfg)
    results = Path(cfg.results_dir)

    per_user = pd.read_parquet(results / "per_user" / "results_check.parquet")
    assert per_user["ndcg@10"].mean() == pytest.approx(res["test"]["ndcg@10"])
    assert per_user.user_id.notna().all() and len(per_user.top_items.iloc[0]) == max(cfg.eval.ks)
    assert (Path(res["run_dir"]) / "per_user_test.parquet").exists()

    history = pd.read_csv(results / "history" / "results_check.csv")
    assert len(history) == len(res["history"]) and "bpr_loss" in history

    runs = pd.read_csv(results / "runs.csv")
    row = runs[runs.run_name == "results_check"].iloc[0]
    assert row["test_ndcg@10"] == pytest.approx(res["test"]["ndcg@10"])
    assert row["model.dim"] == cfg.model.dim and row["archetypes.k"] == 3
    assert "results_dir" not in runs and "data.processed_dir" in runs

    train(replace(cfg, model=replace(cfg.model, name="popularity")))  # no history, new model column value
    runs = pd.read_csv(results / "runs.csv")
    assert (runs.run_name == "results_check").sum() == 1  # a rerun replaces its row
    assert runs.loc[runs.run_name == "results_check", "model"].item() == "popularity"
    assert not (results / "history" / "results_check.csv").exists()
