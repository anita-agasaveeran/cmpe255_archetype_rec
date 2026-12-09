import numpy as np
import pytest

from archetyperec.config import ModelConfig
from archetyperec.eval.metrics import evaluate
from archetyperec.models import build_model


@pytest.mark.parametrize("name", ["popularity", "itemknn", "svd", "ease", "lightgcn"])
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
    assert ndcg("ease", ease_lambda=50.0) > pop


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


def test_design_options_reach_lightgcn():
    cfg = ModelConfig(name="lightgcn", loss="bce", activation="leaky_relu", layer_transform=True, norm="left",
                      layer_combine="last")
    m = build_model(cfg)
    assert (m.loss, m.activation, m.layer_transform, m.norm, m.layer_combine) == \
        ("bce", "leaky_relu", True, "left", "last")
    for bad in ({"loss": "hinge"}, {"activation": "relu6"}, {"norm": "right"}, {"layer_combine": "sum"}):
        with pytest.raises(ValueError):
            build_model(ModelConfig(name="lightgcn", **bad))


def test_left_normalization_averages_neighbours(small_data):
    from archetyperec.models.lightgcn import normalized_adjacency

    left = normalized_adjacency(small_data.train, "left").to_dense().numpy()
    rows = left.sum(1)
    has_edges = np.asarray(small_data.train.sum(1)).ravel() > 0
    assert np.allclose(rows[:small_data.n_users][has_edges], 1, atol=1e-5)  # each row is an average
    sym = normalized_adjacency(small_data.train).to_dense().numpy()
    assert np.allclose(sym, sym.T, atol=1e-6) and not np.allclose(left, left.T)


def test_layer_combine_last_and_transforms():
    import torch

    from archetyperec.models.lightgcn import LightGCN

    torch.manual_seed(0)
    emb = torch.randn(5, 4)
    adj = torch.eye(5).to_sparse()  # identity graph: every layer is the input, times W
    w = [2 * torch.eye(4), 3 * torch.eye(4)]
    last = LightGCN(layers=2, layer_combine="last", device="cpu")._propagate(emb, adj, w)
    assert torch.allclose(last, 6 * emb)
    mean = LightGCN(layers=2, device="cpu")._propagate(emb, adj, w)
    assert torch.allclose(mean, (1 + 2 + 6) / 3 * emb)
    act = LightGCN(layers=1, activation="leaky_relu", layer_combine="last", device="cpu")._propagate(-emb.abs(), adj)
    assert torch.allclose(act, -0.2 * emb.abs())


@pytest.mark.parametrize("opt", [{"loss": "bce"}, {"layer_transform": True, "activation": "leaky_relu"},
                                 {"norm": "left"}, {"layer_combine": "last"}])
def test_lightgcn_variants_train(small_data, opt):
    cfg = ModelConfig(name="lightgcn", dim=16, layers=2, epochs=4, batch_size=1024, lr=0.01, eval_every=2,
                      device="cpu", **opt)
    m = build_model(cfg)
    m.fit(small_data.train, small_data.val,
          evaluate=lambda mm: evaluate(mm, small_data.val, small_data.train, [10]), select_metric="ndcg@10")
    assert np.isfinite(m.user_factors).all() and m.best_val > 0
    assert f"{m.loss}_loss" in m.history[0]


def test_ease_matches_its_constrained_least_squares_solution():
    # EASE: min ||X - X B||^2 + lam ||B||^2 with diag(B) = 0. Column j only uses the other
    # columns, so it is a ridge regression of game j on every other game.
    import scipy.sparse as sp

    from archetyperec.models.baselines import EASE

    rng = np.random.default_rng(0)
    x = (rng.random((40, 6)) < 0.4).astype(np.float64)
    lam = 3.0
    model = EASE(lam=lam).fit(sp.csr_matrix(x))
    assert np.allclose(np.diag(model.B), 0)
    for j in range(6):
        others = [i for i in range(6) if i != j]
        a = x[:, others]
        w = np.linalg.solve(a.T @ a + lam * np.eye(5), a.T @ x[:, j])
        assert np.allclose(model.B[others, j], w, atol=1e-5)
    assert np.allclose(model.score(np.arange(3)), x[:3] @ model.B, atol=1e-5)
