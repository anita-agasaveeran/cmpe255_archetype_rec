import numpy as np
import pytest

from archetyperec.config import ModelConfig
from archetyperec.eval.metrics import evaluate
from archetyperec.models import build_model


@pytest.mark.parametrize("name", ["popularity", "itemknn", "svd", "lightgcn"])
def test_models_train_and_score(small_data, name):
    cfg = ModelConfig(name=name, dim=16, svd_dim=8, layers=2, epochs=3, batch_size=1024, lr=0.01, eval_every=1)
    model = build_model(cfg).fit(small_data.train, small_data.val)
    s = model.score(np.arange(5))
    assert s.shape == (5, small_data.n_items)
    assert np.isfinite(s).all()


def test_learned_models_beat_popularity(small_data):
    def ndcg(name, **kw):
        cfg = ModelConfig(name=name, dim=16, layers=2, epochs=8, batch_size=1024, lr=0.01, **kw)
        m = build_model(cfg).fit(small_data.train, small_data.val)
        return evaluate(m, small_data.test, small_data.train + small_data.val, [10])["ndcg@10"]

    pop = ndcg("popularity")
    assert ndcg("svd") > pop
    assert ndcg("lightgcn") > pop


def test_augmentation_settings_reach_lightgcn():
    cfg = ModelConfig(name="lightgcn", edge_dropout=0.2, neg_sampling="popularity", neg_alpha=0.5)
    model = build_model(cfg)
    assert (model.edge_dropout, model.neg_sampling, model.neg_alpha) == (0.2, "popularity", 0.5)
    with pytest.raises(ValueError):
        build_model(ModelConfig(name="lightgcn", edge_dropout=1.0))
    with pytest.raises(ValueError):
        build_model(ModelConfig(name="lightgcn", neg_sampling="hard"))


def test_drop_edges_keeps_a_random_subset(small_data):
    from archetyperec.models.lightgcn import drop_edges

    kept = drop_edges(small_data.train, 0.3, np.random.default_rng(0))
    share = kept.nnz / small_data.train.nnz
    assert 0.65 < share < 0.75
    assert (kept - kept.multiply(small_data.train)).nnz == 0  # no new edges
    assert drop_edges(small_data.train, 0.0, np.random.default_rng(0)).nnz == small_data.train.nnz


def test_popularity_negatives_follow_count_power(small_data):
    from archetyperec.models.lightgcn import LightGCN

    model = LightGCN(neg_sampling="popularity", neg_alpha=0.75, device="cpu")
    cdf = model._negative_cdf(small_data.train)
    draws = model._negatives(np.random.default_rng(0), 200_000, small_data.n_items, cdf)
    counts = np.asarray(small_data.train.sum(0)).ravel()
    expected = counts ** 0.75 / (counts ** 0.75).sum()
    observed = np.bincount(draws, minlength=small_data.n_items) / len(draws)
    assert np.abs(observed - expected).max() < 0.005
    assert observed[counts == 0].sum() == 0
    assert LightGCN(device="cpu")._negative_cdf(small_data.train) is None


@pytest.mark.parametrize("aug", [{"edge_dropout": 0.2}, {"neg_sampling": "popularity"}])
def test_augmented_lightgcn_beats_popularity(small_data, aug):
    def ndcg(name, **kw):
        cfg = ModelConfig(name=name, dim=16, layers=2, epochs=8, batch_size=1024, lr=0.01, device="cpu", **kw)
        m = build_model(cfg).fit(small_data.train, small_data.val)
        return m, evaluate(m, small_data.test, small_data.train + small_data.val, [10])["ndcg@10"]

    _, pop = ndcg("popularity")
    model, score = ndcg("lightgcn", **aug)
    assert score > pop
    plain, _ = ndcg("lightgcn")
    assert not np.array_equal(model.user_factors, plain.user_factors)
