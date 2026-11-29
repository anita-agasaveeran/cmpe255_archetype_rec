"""Flag bot-like or otherwise anomalous user accounts.

Steam libraries include accounts that own thousands of games with little or no
playtime (bundle collectors, idling bots, card farmers). They distort
collaborative filtering, so they are removed before training. Detection is
unsupervised (IsolationForest on per-user behaviour features) because there are
no ground-truth bot labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = [
    "log_n_items",
    "log_total_playtime",
    "log_median_playtime",
    "frac_under_1h",
    "frac_recent",
    "top1_share",
]


def user_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-user behaviour features from the *unfiltered* library (all owned games)."""
    g = raw.groupby("user_id")
    pt = raw["playtime_forever"].astype(float)
    feats = pd.DataFrame({
        "n_items": g.size(),
        "total_playtime": g["playtime_forever"].sum(),
        "median_playtime": g["playtime_forever"].median(),
        "frac_under_1h": (pt < 60).groupby(raw["user_id"]).mean(),
        "frac_recent": (raw["playtime_2weeks"] > 0).groupby(raw["user_id"]).mean(),
        "top1_share": g["playtime_forever"].max() / g["playtime_forever"].sum().clip(lower=1),
    })
    feats["log_n_items"] = np.log1p(feats["n_items"])
    feats["log_total_playtime"] = np.log1p(feats["total_playtime"])
    feats["log_median_playtime"] = np.log1p(feats["median_playtime"])
    return feats


def flag_outlier_users(
    raw: pd.DataFrame, contamination: float = 0.01, max_items: int = 5000, seed: int = 0
) -> pd.DataFrame:
    """Return the per-user feature table with an ``is_outlier`` column and an anomaly ``score``.

    Users above ``max_items`` are flagged outright; IsolationForest scores the rest.
    Higher ``score`` means more anomalous.
    """
    feats = user_features(raw)
    hard = feats["n_items"] > max_items
    feats["score"] = 0.0
    feats["is_outlier"] = hard
    rest = feats.loc[~hard, FEATURES]
    if len(rest) > 10 and contamination > 0:
        forest = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
        pred = forest.fit_predict(rest.values)
        feats.loc[~hard, "score"] = -forest.score_samples(rest.values)
        feats.loc[~hard, "is_outlier"] = pred == -1
    feats.loc[hard, "score"] = np.inf
    return feats
