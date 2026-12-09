from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from archetyperec.archetypes.profile import fit_archetypes
from archetyperec.data.dataset import load_processed
from archetyperec.eval.metrics import evaluate
from archetyperec.models.baselines import PureSVD
from archetyperec.models.base import Recommender
from archetyperec.models.fold_in import FoldInRecommender, fold_in, fold_in_bpr, fold_in_mean
from archetyperec.pipeline import evaluate_fold_in, keep_at_most, prepare, train
from archetyperec.serving.artifacts import ServingModel, UnknownItemsError


@pytest.fixture(scope="module")
def svd(small_data):
    return PureSVD(dim=16, seed=0).fit(small_data.train)


@pytest.fixture(scope="module")
def serving(small_data, small_cfg, svd):
    arche = fit_archetypes(svd.user_factors, svd.item_factors, small_data.items, small_cfg.archetypes)
    return ServingModel(svd.user_factors, svd.item_factors, small_data.user_ids.astype(str),
                        small_data.item_ids.astype(str), small_data.all_seen, small_data.items, arche, {})


class _Random(Recommender):
    def __init__(self, n_items):
        self.n_items, self.rng = n_items, np.random.default_rng(0)

    def fit(self, train, val=None, **kwargs):
        return self

    def score(self, users):
        return self.rng.random((len(users), self.n_items))


def test_mean_is_the_average_of_chosen_items():
    V = np.arange(12, dtype=np.float32).reshape(4, 3)
    inputs = sp.csr_matrix(np.array([[1, 0, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=np.float32))
    U = fold_in_mean(V, inputs)
    np.testing.assert_allclose(U[0], (V[0] + V[2]) / 2)
    np.testing.assert_allclose(U[1], 0)
    np.testing.assert_allclose(U[2], V[1:].mean(0))


def test_bpr_is_deterministic_and_leaves_empty_rows_at_zero(svd, small_data):
    inputs = small_data.train[:20].tolil()
    inputs[3, :] = 0
    inputs = inputs.tocsr()
    a = fold_in_bpr(svd.item_factors, inputs, steps=30, seed=1)
    b = fold_in_bpr(svd.item_factors, inputs, steps=30, seed=1)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[3], 0)
    np.testing.assert_allclose(fold_in_bpr(svd.item_factors, inputs, steps=0), fold_in_mean(svd.item_factors, inputs))
    with pytest.raises(ValueError):
        fold_in(svd.item_factors, inputs, method="magic")


@pytest.mark.parametrize("method", ["mean", "bpr"])
def test_fold_in_ranks_held_out_games_above_random(svd, small_data, method):
    folded = FoldInRecommender(svd.item_factors, small_data.train, method)
    excl = small_data.train + small_data.val
    got = evaluate(folded, small_data.test, excl, [10])["ndcg@10"]
    rand = evaluate(_Random(small_data.n_items), small_data.test, excl, [10])["ndcg@10"]
    assert got > 2 * rand


def test_keep_at_most():
    m = sp.random(30, 40, density=0.3, format="csr", random_state=0)
    out = keep_at_most(m, 3, seed=0)
    assert (out.getnnz(axis=1) == np.minimum(m.getnnz(axis=1), 3)).all()
    assert ((out - out.multiply(m > 0)).nnz == 0)  # only original entries are kept
    assert (keep_at_most(m, 3, seed=0) != out).nnz == 0


def test_recommend_for_new_visitor(serving, small_data):
    chosen = [str(i) for i in small_data.item_ids[[0, 5, 9]]]
    out = serving.recommend_for_items(chosen + [chosen[0]], k=10)  # duplicate is ignored
    assert out["n_input"] == 3 and out["warning"] is None
    assert len(out["items"]) == 10 and not {d["item_id"] for d in out["items"]} & set(chosen)
    weights = np.array([d["weight"] for d in out["archetypes"]])
    assert (weights >= 0).all() and abs(weights.sum() - 1) < 1e-6
    assert serving.recommend_for_items(chosen, method="mean")["n_input"] == 3
    assert serving.recommend_for_items(chosen[:1])["warning"]

    with pytest.raises(UnknownItemsError) as err:
        serving.recommend_for_items(chosen + ["nope", "also-nope"])
    assert isinstance(err.value, KeyError) and err.value.item_ids == ["nope", "also-nope"]
    with pytest.raises(ValueError):
        serving.recommend_for_items([])
    with pytest.raises(ValueError):
        serving.recommend_for_items(chosen, method="magic")


def test_remix_for_new_visitor(serving, small_data):
    chosen = [str(i) for i in small_data.item_ids[[0, 5, 9]]]
    base = [d["item_id"] for d in serving.recommend_for_items(chosen, k=10)["items"]]
    out = serving.remix_for_items(chosen, [0, 0, 2], k=10)
    assert [d["item_id"] for d in out["items"]] != base
    assert out["archetypes"][0] == {"archetype": 2, "label": serving.archetypes.descriptions[2]["label"],
                                    "weight": 1.0}
    with pytest.raises(ValueError):
        serving.remix_for_items(chosen, [1, 0])
    no_arche = replace(serving, archetypes=None)
    assert no_arche.recommend_for_items(chosen)["archetypes"] is None
    with pytest.raises(RuntimeError):
        no_arche.remix_for_items(chosen, [1, 0, 0])


def test_evaluate_fold_in(small_cfg):
    prepare(small_cfg, synthetic=True)
    cfg = replace(small_cfg, run_name="fold_in_svd", model=replace(small_cfg.model, name="svd"))
    res = train(cfg)
    table = evaluate_fold_in(res["run_dir"], {"fold_in.eval_n_input": ["all", 3], "fold_in.steps": 20},
                             verbose=False)
    assert set(zip(table.n_input, table.method)) == {
        ("all", "learned"), ("all", "popularity"), ("all", "itemknn"), ("all", "mean"), ("all", "bpr"),
        ("3", "popularity"), ("3", "itemknn"), ("3", "mean"), ("3", "bpr")}
    learned = table[table.method == "learned"].iloc[0]
    for key, value in res["test"].items():
        assert learned[key] == pytest.approx(value)
    folded = table[table.method.isin(["mean", "bpr"])]
    assert folded.arch_tv.between(0, 1).all() and folded.arch_same_top.between(0, 1).all()
    assert (table[table.n_input == "3"].mean_input <= 3).all()
    saved = pd.read_csv(f"{cfg.results_dir}/fold_in/fold_in_svd.csv")
    assert len(saved) == len(table)
    with pytest.raises(ValueError):
        evaluate_fold_in(res["run_dir"], {"model.dim": 8})


def test_cold_start_split_leaves_players_out_of_training(small_cfg):
    prepare(small_cfg, synthetic=True)
    assert load_processed(small_cfg.data.processed_dir, small_cfg.split).cold is None
    split = replace(small_cfg.split, cold_user_frac=0.2)
    data = load_processed(small_cfg.data.processed_dir, split)
    cold = data.cold
    assert not set(cold.user_ids) & set(data.user_ids)
    n_players = len(cold.user_ids) + len(data.user_ids)
    assert len(cold.user_ids) == round(0.2 * n_players)
    assert cold.query.shape == cold.target.shape == (len(cold.user_ids), data.n_items)
    assert cold.query.multiply(cold.target).nnz == 0  # a game is either told or hidden
    assert (cold.query.getnnz(axis=1) >= 1).all()
    # Deterministic: the same settings give the same players and games.
    again = load_processed(small_cfg.data.processed_dir, split).cold
    assert np.array_equal(again.user_ids, cold.user_ids) and (again.query != cold.query).nnz == 0


def test_evaluate_fold_in_on_cold_start_players(small_cfg):
    prepare(small_cfg, synthetic=True)
    cfg = replace(small_cfg, run_name="fold_in_cold", model=replace(small_cfg.model, name="svd"),
                  split=replace(small_cfg.split, cold_user_frac=0.2))
    res = train(cfg)
    run_ids = np.load(f"{res['run_dir']}/ids.npz", allow_pickle=True)["user_ids"].astype(str)
    cold_ids = load_processed(cfg.data.processed_dir, cfg.split).cold.user_ids.astype(str)
    assert not set(cold_ids) & set(run_ids)  # the held-out players got no vector

    table = evaluate_fold_in(res["run_dir"], {"fold_in.eval_n_input": ["all", 3], "fold_in.steps": 20},
                             verbose=False)
    cold = table[table.players == "cold"]
    assert set(zip(cold.n_input, cold.method)) == {
        (n, m) for n in ("all", "3") for m in ("popularity", "itemknn", "mean", "bpr")}
    assert (cold.n_users > 0).all() and (cold.n_users <= len(cold_ids)).all()
    assert "arch_tv" not in cold or cold.arch_tv.isna().all()  # no learned weights to compare with
    assert (cold[cold.n_input == "3"].mean_input <= 3).all()
    # The warm stand-in still runs, and `learned` still reproduces the run's test numbers.
    learned = table[(table.players == "warm") & (table.method == "learned")].iloc[0]
    assert learned["ndcg@20"] == pytest.approx(res["test"]["ndcg@20"])


def test_tune_fold_in_on_validation(small_cfg):
    import yaml

    from archetyperec.tune import tune_fold_in

    prepare(small_cfg, synthetic=True)
    cfg = replace(small_cfg, run_name="fold_in_tune", model=replace(small_cfg.model, name="svd"))
    res = train(cfg)
    table = tune_fold_in(res["run_dir"], trials=3, n_input=("all", 3), max_users=60, verbose=False)
    assert len(table) == 3 and (table.state == "COMPLETE").all()
    first = table.sort_values("number").iloc[0]  # the run's own settings come first, as the baseline
    f = cfg.fold_in
    assert (first["fold_in.steps"], first["fold_in.lr"], first["fold_in.reg"], first["fold_in.prior"]) == \
        (f.steps, f.lr, f.reg, f.prior)
    col = f"val_{cfg.eval.select_metric}_n"
    assert {col + "all", col + "3"} <= set(table.columns)
    assert np.allclose(table.value, (table[col + "all"] + table[col + "3"]) / 2)
    out = f"{cfg.results_dir}/tuning/fold_in_fold_in_tune"
    best = yaml.safe_load(open(f"{out}/best.yaml"))
    assert best["score"] >= best["baseline_score"] and set(best["set"]) == {
        "fold_in.steps", "fold_in.lr", "fold_in.reg", "fold_in.prior"}
    # Resuming with the same total runs nothing new.
    assert len(tune_fold_in(res["run_dir"], trials=3, n_input=("all", 3), max_users=60, verbose=False)) == 3


def _check_explained(items, k_arch):
    for d in items:
        e = d["explanation"]
        parts = [p["contribution"] for p in e["archetypes"]]
        assert len(parts) == k_arch and parts == sorted(parts, reverse=True)
        assert abs(e["average_player"] + sum(parts) + e["other"] - d["score"]) < 1e-3 * max(1, abs(d["score"]))
        assert e["main_archetype"] == (e["archetypes"][0]["archetype"] if parts[0] > 0 else None)


def test_explanations_add_up_to_the_score(serving, small_data):
    k_arch = serving.archetypes.k
    user = str(small_data.user_ids[0])
    plain = serving.recommend(user, k=5)
    explained = serving.recommend(user, k=5, explain=True)
    assert "explanation" not in plain[0]
    assert [d["item_id"] for d in explained] == [d["item_id"] for d in plain]
    _check_explained(explained, k_arch)
    weights = {w["archetype"]: w["weight"] for w in serving.user_archetypes(user)}
    assert all(abs(p["weight"] - weights[p["archetype"]]) < 1e-6 for p in explained[0]["explanation"]["archetypes"])

    remixed = serving.remix(user, [0, 0, 1], k=5, explain=True)
    _check_explained(remixed, k_arch)
    assert {p["archetype"]: p["weight"] for p in remixed[0]["explanation"]["archetypes"]} == {0: 0.0, 1: 0.0, 2: 1.0}

    chosen = [str(i) for i in small_data.item_ids[[0, 5, 9]]]
    _check_explained(serving.recommend_for_items(chosen, k=5, explain=True)["items"], k_arch)
    _check_explained(serving.remix_for_items(chosen, [1, 1, 0], k=5, explain=True)["items"], k_arch)

    no_arche = replace(serving, archetypes=None)
    assert len(no_arche.recommend(user, k=5)) == 5
    with pytest.raises(RuntimeError):
        no_arche.recommend(user, k=5, explain=True)
    with pytest.raises(RuntimeError):
        no_arche.recommend_for_items(chosen, explain=True)
