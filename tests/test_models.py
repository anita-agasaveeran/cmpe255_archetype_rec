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
