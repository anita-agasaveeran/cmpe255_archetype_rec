"""POST /recommend: the endpoint the web app uses for visitors who are not in the dataset.

``tests/test_fold_in.py`` covers the model-level behaviour. These tests cover the HTTP
contract instead, because that is what the app and the graders actually touch: status
codes, the shape of the response, and the two error cases.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from archetyperec.pipeline import prepare, train
from archetyperec.serving.api import create_app


@pytest.fixture(scope="module")
def client(small_cfg):
    prepare(small_cfg, synthetic=True)
    return TestClient(create_app(train(small_cfg)["run_dir"]))


@pytest.fixture(scope="module")
def games(client):
    """Three game IDs that are certainly in the catalogue."""
    return [str(i) for i in client.app.state.model.item_ids[:3]]


def test_recommends_from_a_short_library(client, games):
    body = client.post("/recommend", json={"item_ids": games, "k": 5}).json()
    assert len(body["items"]) == 5
    assert body["n_input"] == 3
    assert body["warning"] is None
    # The visitor already plays these, so recommending them back would be useless.
    assert not set(games) & {item["item_id"] for item in body["items"]}
    weights = [a["weight"] for a in body["archetypes"]]
    assert weights == sorted(weights, reverse=True)


def test_duplicates_do_not_count_twice(client, games):
    body = client.post("/recommend", json={"item_ids": games + games}).json()
    assert body["n_input"] == 3


def test_too_few_games_warns_but_still_answers(client, games):
    body = client.post("/recommend", json={"item_ids": games[:1], "k": 3}).json()
    assert body["warning"] is not None and body["n_input"] == 1
    assert len(body["items"]) == 3


def test_unknown_games_return_404_naming_them(client, games):
    r = client.post("/recommend", json={"item_ids": games + ["no-such-game", "also-missing"]})
    assert r.status_code == 404
    # The app highlights the offending IDs, so the list matters, not the message.
    assert sorted(r.json()["detail"]["item_ids"]) == ["also-missing", "no-such-game"]


def test_empty_library_is_422(client):
    assert client.post("/recommend", json={"item_ids": []}).status_code == 422


def test_weights_re_rank_the_result(client, games):
    k = len(client.app.state.model.archetypes.descriptions)
    plain = client.post("/recommend", json={"item_ids": games, "k": 5}).json()
    pushed = client.post("/recommend", json={"item_ids": games, "k": 5,
                                             "weights": [1.0] + [0.0] * (k - 1)}).json()
    assert pushed["archetypes"][0]["weight"] == pytest.approx(1.0)
    assert [i["item_id"] for i in plain["items"]] != [i["item_id"] for i in pushed["items"]]


def test_explanations_add_up_to_the_score(client, games):
    body = client.post("/recommend", json={"item_ids": games, "k": 5, "explain": True}).json()
    for item in body["items"]:
        e = item["explanation"]
        parts = e["average_player"] + e["other"] + sum(a["contribution"] for a in e["archetypes"])
        # An explanation that does not reconstruct the score is decoration, not an explanation.
        assert parts == pytest.approx(item["score"], abs=1e-3)
        contributions = [a["contribution"] for a in e["archetypes"]]
        assert contributions == sorted(contributions, reverse=True)
        assert e["main_archetype"] is None or contributions[0] > 0
