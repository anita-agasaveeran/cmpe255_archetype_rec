import numpy as np
import pandas as pd

from archetyperec.archetypes import aa
from archetyperec.archetypes.profile import fit_archetypes
from archetyperec.config import ArchetypeConfig, ModelConfig
from archetyperec.models import build_model


def test_weights_on_simplex():
    rng = np.random.default_rng(0)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    S_true = rng.dirichlet([0.5, 0.5, 0.5], size=300)
    X = S_true @ corners
    fit = aa.fit_aa(X, 3, n_iter=200)
    assert np.allclose(fit["S"].sum(1), 1, atol=1e-6) and (fit["S"] >= -1e-9).all()
    assert aa.variance_explained(X, fit["rss"]) > 0.98


def test_profile_and_remix(small_data):
    model = build_model(ModelConfig(name="svd", svd_dim=16)).fit(small_data.train)
    arch = fit_archetypes(model.user_factors, model.item_factors, small_data.items, ArchetypeConfig(k=3, n_iter=80))
    assert arch.weights.shape == (small_data.n_users, 3)
    assert len(arch.descriptions) == 3 and arch.descriptions[0]["top_items"]

    u = 0
    same = arch.remix(model.user_factors[u], arch.weights[u], arch.weights[u])
    assert np.allclose(same, model.user_factors[u], atol=1e-5), "unchanged weights must keep the user vector"
    pure = arch.remix(model.user_factors[u], arch.weights[u], np.eye(3)[1])
    assert not np.allclose(pure, model.user_factors[u])


def test_trim_leaves_a_few_extreme_users_out_of_the_fit():
    # 3 broad groups of 300 users each, plus 5 users far out in a fourth direction: untrimmed,
    # archetypes are spent on those 5; trimmed, none is, but they still get weights.
    rng = np.random.default_rng(0)
    corners = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    broad = rng.dirichlet([0.3] * 3, size=900) @ corners + rng.normal(0, 0.02, (900, 4))
    far = np.array([0, 0, 0, 6.0]) + rng.normal(0, 0.05, (5, 4))
    users = np.vstack([broad, far])
    items, item_factors = pd.DataFrame({"item_id": ["a"], "title": ["a"], "tags": [[]]}), np.ones((1, 4))

    def niche_share(trim):
        arch = fit_archetypes(users, item_factors, items, ArchetypeConfig(k=4, n_iter=300, trim=trim, top_items=1))
        assert arch.weights.shape == (905, 4)
        return float((arch.archetypes[:, 3] > 3).mean())  # share of archetypes out at the far users

    assert niche_share(0.0) > 0
    assert niche_share(0.01) == 0.0
    with np.testing.assert_raises(ValueError):
        fit_archetypes(users, item_factors, items, ArchetypeConfig(k=4, trim=1.0))
