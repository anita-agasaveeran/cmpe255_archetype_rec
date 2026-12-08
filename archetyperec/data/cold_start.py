"""Whole-user cold-start split for evaluating new-user ("build my library") fold-in.

Owner: Part A (Salih Eren Yuzbasioglu — Data and methodology).

Unlike ``split_per_user`` (where every user appears in training), ``split_cold_start_users``
holds out a seeded fraction of *entire users* before training. Each held-out cold user's
interactions are split into:
- ``cold_query``: observed games used at inference time to fold the new user into embedding space
- ``cold_target``: hidden ground-truth games used to score cold-start recall/nDCG
Warm users receive the standard per-user ``train`` / ``val`` / ``test`` split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .split import split_per_user


def split_cold_start_users(
    df: pd.DataFrame,
    cold_user_frac: float = 0.1,
    query_frac: float = 0.5,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Return ``df`` with a ``split`` column in
    ``{"train", "val", "test", "cold_query", "cold_target"}``.

    Guarantees:
    - Zero overlap between warm user IDs and cold user IDs.
    - Every cold user has at least 1 ``cold_query`` item and (when they have >=2 items)
      at least 1 ``cold_target`` item.
    - Every warm user keeps at least 1 ``train`` item.
    """
    if not 0 < cold_user_frac < 1:
        raise ValueError("cold_user_frac must be in (0, 1)")
    if not 0 < query_frac < 1:
        raise ValueError("query_frac must be in (0, 1)")

    rng = np.random.default_rng(seed)
    users = np.sort(df["user_id"].unique())
    n_cold = max(1, int(round(len(users) * cold_user_frac)))
    if n_cold >= len(users):
        raise ValueError("Not enough users to hold out cold users and still train warm users")

    cold_users = set(rng.choice(users, size=n_cold, replace=False).tolist())
    warm_mask = ~df["user_id"].isin(cold_users)

    warm_df = split_per_user(df.loc[warm_mask].copy(), val_frac=val_frac, test_frac=test_frac, seed=seed)

    cold_df = df.loc[~warm_mask].sort_values(["user_id", "item_id"]).reset_index(drop=True).copy()
    key = rng.random(len(cold_df))
    rank = pd.Series(key).groupby(cold_df["user_id"].values).rank(method="first").to_numpy() - 1
    n = cold_df["user_id"].map(cold_df["user_id"].value_counts()).to_numpy()

    # Keep at least 1 query item and (if n >= 2) at least 1 target item.
    n_query = np.maximum(1, np.floor(n * query_frac).astype(int))
    n_query = np.where(n >= 2, np.minimum(n_query, n - 1), 1)

    cold_split = np.where(rank < n_query, "cold_query", "cold_target")
    cold_df["split"] = cold_split

    return pd.concat([warm_df, cold_df], ignore_index=True)


def cold_start_summary(split_df: pd.DataFrame) -> dict:
    """Return user and interaction counts per split bucket for reporting."""
    counts = split_df["split"].value_counts().to_dict()
    warm_users = int(split_df.loc[split_df["split"].isin(["train", "val", "test"]), "user_id"].nunique())
    cold_users = int(split_df.loc[split_df["split"].isin(["cold_query", "cold_target"]), "user_id"].nunique())
    return {
        "warm_users": warm_users,
        "cold_users": cold_users,
        "rows_by_split": {str(k): int(v) for k, v in counts.items()},
    }
