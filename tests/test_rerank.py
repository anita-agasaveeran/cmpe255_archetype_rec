from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from archetyperec.eval.metrics import top_k
from archetyperec.models.baselines import PureSVD
from archetyperec.models.rerank import MMRReranker, intra_list_distance, jaccard, mmr_order, tag_sets


@pytest.fixture(scope="module")
def svd(small_data):
    return PureSVD(dim=16, seed=0).fit(small_data.train)


def test_mmr_order_follows_relevance_at_zero_and_spreads_out_at_one():
    rel = np.array([[1.0, 0.9, 0.8, 0.1]])
    valid = np.ones_like(rel, dtype=bool)
    sims = np.array([[[1, .99, .0, .5], [.99, 1, .1, .5], [.0, .1, 1, .5], [.5, .5, .5, 1]]], dtype=np.float32)
    order, ok = mmr_order(rel, valid, sims, 0.0, 4)
    assert order.tolist() == [[0, 1, 2, 3]] and ok.all()
    order, _ = mmr_order(rel, valid, sims, 0.5, 4)
    assert order[0, :2].tolist() == [0, 2]  # 1 is a near-copy of 0, so 2 comes before it
    order, ok = mmr_order(rel, np.array([[True, False, True, False]]), sims, 1.0, 4)
    assert set(order[0, ok[0]].tolist()) == {0, 2} and ok[0].tolist() == [True, True, False, False]


def test_jaccard_matches_the_tag_sets():
    tags = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    sims = jaccard(np.array([[0, 1, 2]]), tags, tags.sum(1))[0]
    assert np.allclose(sims, [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]])


def test_reranker_keeps_the_base_at_zero_and_never_shows_excluded_games(svd, small_data):
    users = np.arange(40)
    exclude = small_data.train
    tags = tag_sets(small_data.items)
    base = svd.score(users).astype(np.float32)
    base[exclude[users].nonzero()] = -np.inf
    plain = MMRReranker(svd, exclude, similarity="tags", tags=tags, diversity=0.0).score(users)
    assert np.array_equal(top_k(plain, 20), top_k(base, 20))
    # A tiny weight must keep the base order too: the re-ranked positions are exact.
    nearly = MMRReranker(svd, exclude, similarity="tags", tags=tags, diversity=1e-9, depth=50, chunk=7).score(users)
    assert np.array_equal(top_k(nearly, 50), top_k(base, 50))

    prev = intra_list_distance(top_k(base, 10), tags).mean()
    for d in (0.3, 0.7):
        lists = top_k(MMRReranker(svd, exclude, similarity="tags", tags=tags, diversity=d, n_candidates=60, chunk=16).score(users), 20)
        assert not exclude[users[:, None], lists].toarray().any()
        assert all(len(set(l)) == 20 for l in lists)
        now = intra_list_distance(lists[:, :10], tags).mean()
        assert now > prev
        prev = now
    with pytest.raises(ValueError):
        MMRReranker(svd, exclude, similarity="tags", tags=tags, diversity=1.5)
    with pytest.raises(ValueError):
        MMRReranker(svd, exclude)  # vectors by default, and no item_factors given


def test_vector_similarity_spreads_lists_across_the_model_space(svd, small_data):
    users = np.arange(40)
    exclude = small_data.train
    base = svd.score(users).astype(np.float32)
    base[exclude[users].nonzero()] = -np.inf
    unit = svd.item_factors / np.linalg.norm(svd.item_factors, axis=1, keepdims=True)

    def similarity(lists):
        return np.mean([(unit[l] @ unit[l].T)[np.triu_indices(len(l), 1)].mean() for l in lists])

    def vec(d, **kw):
        return MMRReranker(svd, exclude, similarity="vectors", item_factors=svd.item_factors, diversity=d, **kw)

    assert np.array_equal(top_k(vec(1e-9, depth=50).score(users), 50), top_k(base, 50))
    lists = top_k(vec(0.5, n_candidates=60).score(users), 10)
    assert not exclude[users[:, None], lists].toarray().any()
    assert similarity(lists) < similarity(top_k(base, 10))


def test_intra_list_distance_by_tags():
    items = pd.DataFrame({"genres": [["Action"], ["Action"], ["RPG"]],
                          "tags": [["FPS"], ["FPS"], ["Fantasy"]]})
    tags = tag_sets(items)
    d = intra_list_distance(np.array([[0, 1], [0, 2], [0, 1]]), tags)
    assert np.allclose(d, [0.0, 1.0, 0.0])
    d3 = intra_list_distance(np.array([[0, 1, 2]]), tags)
    assert np.allclose(d3, [2 / 3])


def test_evaluate_rerank(small_cfg):
    from archetyperec.pipeline import evaluate_rerank, prepare, train

    prepare(small_cfg, synthetic=True)
    res = train(replace(small_cfg, run_name="rerank_check"))
    table = evaluate_rerank(res["run_dir"], (0.0, 0.5), n_candidates=50, similarity="tags")
    assert len(table) == 4 and set(table["split"]) == {"val", "test"} and set(table["similarity"]) == {"tags"}
    vec = evaluate_rerank(res["run_dir"], (0.5,), n_candidates=50, verbose=False)  # vectors by default
    assert len(vec) == 4 and (Path(res["run_dir"]) / "rerank_vectors.csv").exists()
    assert abs(vec[(vec["split"] == "test") & (vec["diversity"] == 0.0)].iloc[0]["ndcg@10"]
               - res["test"]["ndcg@10"]) < 1e-6
    assert (table.loc[table["diversity"] == 0.0, ["delta", "delta_lo", "delta_hi"]] == 0).all().all()
    assert (table["delta_lo"] <= table["delta"]).all() and (table["delta"] <= table["delta_hi"]).all()
    zero = table[(table["split"] == "test") & (table["diversity"] == 0.0)].iloc[0]
    assert abs(zero["ndcg@10"] - res["test"]["ndcg@10"]) < 1e-6
    for split in ("val", "test"):
        t = table[table["split"] == split].set_index("diversity")
        assert 0 <= t.loc[0.5, "ild@10"] <= 1 and 0 <= t.loc[0.5, "pop_share@10"] <= 1
