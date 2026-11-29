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
