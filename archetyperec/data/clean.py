"""Turn raw libraries into a clean implicit-feedback interaction table.

Steps (each is counted in the returned report, for the KDD / CRISP-DM write-up):
  1. drop duplicate (user, item) rows, keeping the largest playtime
  2. flag and remove bot-like users (on the full, unfiltered library)
  3. drop games with no metadata (keeps every recommendation explainable)
  4. keep interactions with at least ``min_playtime_minutes`` played
  5. optional random user sample for development runs
  6. k-core filter until every user and item meets the minimum counts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DataConfig
from .outliers import flag_outlier_users


def _counts(df: pd.DataFrame) -> dict:
    return {"interactions": int(len(df)), "users": int(df.user_id.nunique()), "items": int(df.item_id.nunique())}


def k_core(df: pd.DataFrame, min_user_items: int, min_item_users: int, max_rounds: int = 50) -> pd.DataFrame:
    for _ in range(max_rounds):
        before = len(df)
        item_n = df.item_id.map(df.item_id.value_counts())
        df = df[item_n >= min_item_users]
        user_n = df.user_id.map(df.user_id.value_counts())
        df = df[user_n >= min_user_items]
        if len(df) == before:
            break
    return df


def clean_interactions(
    raw: pd.DataFrame, items: pd.DataFrame, cfg: DataConfig, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (interactions, outlier_table, report)."""
    report: dict = {"raw": _counts(raw)}

    df = raw.sort_values("playtime_forever", ascending=False).drop_duplicates(["user_id", "item_id"])
    report["dedup"] = _counts(df)

    outlier_table = pd.DataFrame()
    if cfg.outliers.enabled:
        outlier_table = flag_outlier_users(df, cfg.outliers.contamination, cfg.outliers.max_items, seed)
        bad = set(outlier_table.index[outlier_table.is_outlier])
        df = df[~df.user_id.isin(bad)]
        report["outliers_removed"] = len(bad)
    report["after_outliers"] = _counts(df)

    if not cfg.impute_missing_metadata:
        df = df[df.item_id.isin(set(items.item_id))]
    report["has_metadata"] = _counts(df)
    report["impute_missing_metadata"] = bool(cfg.impute_missing_metadata)

    df = df[df.playtime_forever >= cfg.min_playtime_minutes]
    report["min_playtime"] = _counts(df)

    if cfg.sample_users:
        users = df.user_id.unique()
        if len(users) > cfg.sample_users:
            keep = np.random.default_rng(seed).choice(users, cfg.sample_users, replace=False)
            df = df[df.user_id.isin(set(keep))]
        report["sampled"] = _counts(df)

    df = k_core(df, cfg.min_user_items, cfg.min_item_users)
    report["k_core"] = _counts(df)
    n_u, n_i = report["k_core"]["users"], report["k_core"]["items"]
    report["density"] = float(len(df) / max(n_u * n_i, 1))
    return df.reset_index(drop=True), outlier_table, report
