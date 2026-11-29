"""Per-user random hold-out split.

The Steam library data has no purchase timestamps, so a time-based split is not
possible. Instead, for every user a seeded random share of their games goes to
validation and test; every user keeps at least one training game. The same seed
gives the same split on every machine, which keeps results comparable across
runs and across the course repos built on this base.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_per_user(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.DataFrame:
    """Return ``df`` with a ``split`` column in {"train", "val", "test"}."""
    if not 0 <= val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac must be in [0, 1)")
    rng = np.random.default_rng(seed)
    df = df.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    key = rng.random(len(df))
    rank = pd.Series(key).groupby(df.user_id.values).rank(method="first").to_numpy() - 1  # 0-based
    n = df.user_id.map(df.user_id.value_counts()).to_numpy()

    n_test = np.floor(n * test_frac).astype(int)
    n_val = np.floor(n * val_frac).astype(int)
    # Always keep at least one training item.
    overflow = np.maximum(n_test + n_val - (n - 1), 0)
    n_val = np.maximum(n_val - overflow, 0)

    split = np.full(len(df), "train", dtype=object)
    split[rank < n_test] = "test"
    split[(rank >= n_test) & (rank < n_test + n_val)] = "val"
    out = df.copy()
    out["split"] = split
    return out
