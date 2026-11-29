import numpy as np
import pandas as pd

from archetyperec.config import DataConfig, OutlierConfig
from archetyperec.data.clean import clean_interactions, k_core
from archetyperec.data.split import split_per_user


def test_outlier_filter_removes_bots(synthetic_raw):
    raw, items, _ = synthetic_raw
    # 10 bots among ~610 accounts (1.6%), so allow a 3% outlier budget
    cfg = DataConfig(min_item_users=3, outliers=OutlierConfig(contamination=0.03))
    df, table, report = clean_interactions(raw, items, cfg, seed=0)
    flagged = set(table.index[table.is_outlier])
    bots = {u for u in raw.user_id.unique() if u.startswith("bot_")}
    assert bots <= flagged, "every planted bot should be flagged"
    assert not df.user_id.isin(bots).any()
    assert report["outliers_removed"] >= len(bots)


def test_k_core_holds():
    df = pd.DataFrame({"user_id": list("aaabbbcd"), "item_id": list("xyzxyzxw")})
    out = k_core(df, min_user_items=2, min_item_users=2)
    assert (out.user_id.value_counts() >= 2).all()
    assert (out.item_id.value_counts() >= 2).all()
    assert set(out.user_id) == {"a", "b"}


def test_split_is_deterministic_and_keeps_training(synthetic_raw):
    raw, items, _ = synthetic_raw
    df, _, _ = clean_interactions(raw, items, DataConfig(min_item_users=3), seed=0)
    a = split_per_user(df, 0.1, 0.2, seed=7)
    b = split_per_user(df.sample(frac=1, random_state=3), 0.1, 0.2, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert (a[a.split == "train"].user_id.value_counts().reindex(a.user_id.unique()) >= 1).all()
    share = a.split.value_counts(normalize=True)
    assert 0.1 < share["test"] < 0.25


def test_matrices_are_disjoint(small_data):
    overlap = small_data.train.multiply(small_data.test).nnz + small_data.train.multiply(small_data.val).nnz
    assert overlap == 0
    assert small_data.items.item_id.tolist() == small_data.item_ids.tolist()


def test_cli_overrides_split_on_spaces():
    from archetyperec.cli import _overrides

    assert _overrides(["a.b=1 c=x", "d=[10,20]"]) == {"a.b": 1, "c": "x", "d": [10, 20]}
