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
