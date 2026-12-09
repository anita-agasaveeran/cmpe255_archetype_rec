import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

pytest.importorskip("mlxtend")

from archetyperec.config import ModelConfig  # noqa: E402
from archetyperec.eval.metrics import evaluate  # noqa: E402
from archetyperec.models import build_model  # noqa: E402
from archetyperec.models.assoc import AssociationRules, mine_rules  # noqa: E402

# 10 users, 4 games. Game 0 is owned by 8, game 1 by 6, both by 5; game 2 by the 4 who own
# 0 and 1 plus one more; game 3 by 1 user.
TOY = sp.csr_matrix(np.array([
    [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0],
    [1, 0, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0],
], dtype=np.float32))


def _rule(rules, ante, cons):
    hit = rules[(rules.antecedent == tuple(ante)) & (rules.consequent == cons)]
    assert len(hit) == 1, (ante, cons)
    return hit.iloc[0]


def test_mined_rules_match_hand_counts():
    rules = mine_rules(TOY, min_support=0.2, min_confidence=0.1, max_len=3)
    r = _rule(rules, [0], 1)  # 5 of the 8 owners of game 0 own game 1
    assert r.support == pytest.approx(0.5) and r.confidence == pytest.approx(5 / 8)
    assert r.lift == pytest.approx((5 / 8) / 0.6)
    r = _rule(rules, [0, 1], 2)  # 4 of the 5 owners of 0 and 1 own game 2
    assert r.confidence == pytest.approx(4 / 5) and r.support == pytest.approx(0.4)
    assert not (rules.consequent == 3).any()  # game 3 is below min_support
    assert set(rules.antecedent.map(len)) == {1, 2}
    pairs_only = mine_rules(TOY, min_support=0.2, min_confidence=0.1, max_len=2)
    assert set(pairs_only.antecedent.map(len)) == {1}


def test_sum_and_max_scoring():
    user = 4  # owns games 0 and 1, not 2
    s = AssociationRules(min_support=0.2, min_confidence=0.1, max_len=3, agg="sum", verbose=False).fit(TOY)
    m = AssociationRules(min_support=0.2, min_confidence=0.1, max_len=3, agg="max", verbose=False).fit(TOY)
    applies = [(_rule(s.rules, a, 2).confidence) for a in ([0], [1], [0, 1])]
    assert s.score([user])[0, 2] == pytest.approx(sum(applies), abs=1e-5)
    assert m.score([user])[0, 2] == pytest.approx(max(applies), abs=1e-5)
    rule = s.top_rule(user, 2)
    assert rule["antecedent"] == [0, 1] and rule["confidence"] == pytest.approx(0.8)
    assert s.top_rule(user, 3) is None


def test_unreached_games_fall_back_to_popularity():
    model = AssociationRules(min_support=0.9, min_confidence=0.1, verbose=False).fit(TOY)  # nothing is frequent
    assert len(model.rules) == 0
    scores = model.score([9])[0]
    assert list(np.argsort(-scores)) == [0, 1, 2, 3]  # most-owned first


def test_segments_mine_rules_separately():
    segments = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    model = AssociationRules(min_support=0.3, min_confidence=0.1, segments=segments, verbose=False).fit(TOY)
    assert set(model.rules.segment) <= {0, 1}
    seg0 = model.rules[model.rules.segment == 0]
    assert _rule(seg0, [0], 1).confidence == pytest.approx(1.0)  # every user in segment 0 owns 0 and 1
    assert (model.rules.groupby("segment").segment_users.first() == 5).all()
    with pytest.raises(ValueError, match="segments"):
        AssociationRules(segments=segments[:4], verbose=False).fit(TOY)


def test_settings_reach_the_model():
    cfg = ModelConfig(name="assoc", assoc_min_support=0.05, assoc_max_len=2, assoc_metric="lift", assoc_agg="max",
                      assoc_segment_run="runs/x_s{seed}", seed=3)
    m = build_model(cfg)
    assert (m.min_support, m.max_len, m.metric, m.agg, m.segment_run) == (0.05, 2, "lift", "max", "runs/x_s3")
    for bad in ({"assoc_metric": "support"}, {"assoc_agg": "mean"}, {"assoc_max_len": 4}):
        with pytest.raises(ValueError):
            build_model(ModelConfig(name="assoc", **bad))


def test_assoc_beats_popularity(small_data):
    def ndcg(name, **kw):
        m = build_model(ModelConfig(name=name, **kw)).fit(small_data.train)
        return evaluate(m, small_data.test, small_data.train + small_data.val, [10])["ndcg@10"]

    assert ndcg("assoc", assoc_min_support=0.05) > ndcg("popularity")


def test_train_saves_rules_and_refuses_a_leaky_segment_run(small_cfg, tmp_path):
    from dataclasses import replace

    from archetyperec.pipeline import prepare, train

    prepare(small_cfg, synthetic=True)
    base = replace(small_cfg, artifacts_dir=str(tmp_path / "a"), results_dir=str(tmp_path / "r"),
                   tensorboard_dir=str(tmp_path / "t"))
    lgcn = train(replace(base, run_name="seg_source"))
    cfg = replace(base, run_name="assoc_seg", model=replace(base.model, name="assoc", assoc_min_support=0.05,
                                                            assoc_segment_run=lgcn["run_dir"]))
    res = train(cfg)
    rules = pd.read_parquet(cfg.run_dir / "rules.parquet")
    assert {"antecedent_ids", "consequent_id", "consequent_title", "segment"} <= set(rules.columns)
    assert rules.segment.nunique() > 1 and res["test"]["ndcg@10"] > 0

    other = replace(cfg, run_name="leaky", split=replace(cfg.split, seed=cfg.split.seed + 1))
    with pytest.raises(ValueError, match="leak"):
        train(other)
