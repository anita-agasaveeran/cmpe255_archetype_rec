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
