import numpy as np
import pytest
import scipy.sparse as sp

from archetyperec.eval.metrics import evaluate, top_k
from archetyperec.models.base import Recommender


class Fixed(Recommender):
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def fit(self, train, val=None, **kw):
        return self

    def score(self, users):
        return self.scores[users]


def test_top_k_order():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(s, 3).tolist() == [[1, 3, 2]]


def test_metrics_hand_computed():
    # one user, 5 items; relevant = {1, 3}; ranking = 1, 0, 3, 2, 4 ; item 4 excluded (seen)
    truth = sp.csr_matrix(np.array([[0, 1, 0, 1, 0]], dtype=np.float32))
    exclude = sp.csr_matrix(np.array([[0, 0, 0, 0, 1]], dtype=np.float32))
    model = Fixed([[0.8, 0.9, 0.2, 0.5, 1.0]])
    m = evaluate(model, truth, exclude, ks=[1, 3])
    assert m["recall@1"] == pytest.approx(0.5)
    assert m["precision@1"] == pytest.approx(1.0)
    assert m["recall@3"] == pytest.approx(1.0)
    ideal = 1 + 1 / np.log2(3)
    assert m["ndcg@3"] == pytest.approx((1 + 1 / np.log2(4)) / ideal)
    assert m["mrr"] == pytest.approx(1.0)


def test_users_without_truth_are_skipped():
    truth = sp.csr_matrix(np.array([[0, 1], [0, 0]], dtype=np.float32))
    exclude = sp.csr_matrix((2, 2), dtype=np.float32)
    m = evaluate(Fixed([[0.0, 1.0], [1.0, 0.0]]), truth, exclude, ks=[1])
    assert m["n_users"] == 1 and m["hit@1"] == 1.0


def test_per_user_table_matches_aggregate(small_data):
    from archetyperec.eval.metrics import evaluate_per_user
    from archetyperec.models.baselines import ItemKNN

    model = ItemKNN(neighbors=20).fit(small_data.train)
    exclude = small_data.train + small_data.val
    ks = [5, 10]
    agg = evaluate(model, small_data.test, exclude, ks)
    means, table = evaluate_per_user(model, small_data.test, exclude, ks)

    assert means == pytest.approx(agg)
    assert len(table) == agg["n_users"]
    for name in ("mrr", "recall@5", "precision@10", "hit@10", "ndcg@10"):
        assert table[name].mean() == pytest.approx(agg[name])
    assert (table.n_heldout == np.diff(small_data.test.indptr)[table.user_index]).all()
    assert (table.n_seen == np.diff(exclude.indptr)[table.user_index]).all()

    # top_items is the ranking the metrics were computed from
    row = table.iloc[0]
    assert len(row.top_items) == 10
    held_out = set(small_data.test[row.user_index].indices)
    hits = [i in held_out for i in row.top_items]
    assert row["hit@10"] == int(any(hits))
    assert row.first_hit_rank == (hits.index(True) + 1 if any(hits) else 0)
    assert not set(row.top_items) & set(exclude[row.user_index].indices)


def test_per_user_hand_computed():
    from archetyperec.eval.metrics import evaluate_per_user

    truth = sp.csr_matrix(np.array([[0, 1, 0, 1, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=np.float32))
    exclude = sp.csr_matrix(np.array([[0, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32))
    model = Fixed([[0.8, 0.9, 0.2, 0.5, 1.0], [1, 1, 1, 1, 1], [0.1, 0.9, 0.8, 0.7, 0.6]])
    _, table = evaluate_per_user(model, truth, exclude, ks=[1, 3])
    assert table.user_index.tolist() == [0, 2]  # user 1 has nothing held out
    assert table.first_hit_rank.tolist() == [1, 0]
    assert table["recall@3"].tolist() == [1.0, 0.0]
    assert table.top_items.iloc[0].tolist() == [1, 0, 3]
