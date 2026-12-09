"""Outlier-detector comparison: IsolationForest vs. LOF vs. ECOD (Should-do 3).

Owner: Part A (Salih Eren Yuzbasioglu — Data and methodology).

Compares three unsupervised anomaly detectors on the same 6 per-user behaviour features:
1. IsolationForest (base pipeline detector)
2. Local Outlier Factor (LOF, density-based)
3. ECOD (Empirical-Cumulative-distribution-based Outlier Detection, Li et al., TKDE 2022)

Reports pairwise Jaccard agreement, score rank correlations, and downstream Item-kNN
nDCG@20 after removing each detector's flagged accounts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew, spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from ..eval.metrics import evaluate
from ..models.baselines import ItemKNN
from .clean import k_core
from .dataset import InteractionData
from .outliers import FEATURES, user_features
from .split import split_per_user


def ecod_scores(X: np.ndarray) -> np.ndarray:
    """Parameter-free ECOD anomaly score (Li et al., TKDE 2022).

    For each feature dimension j, computes left-tail and right-tail empirical CDF
    probabilities, applies skewness-corrected tail weighting, and sums negative
    log-probabilities across dimensions (higher = more anomalous).
    """
    n, d = X.shape
    scores = np.zeros(n, dtype=np.float64)
    eps = 1.0 / (n + 1.0)
    for j in range(d):
        col = X[:, j]
        # Empirical left and right tail probabilities
        p_left = np.clip(rankdata(col, method="average") / (n + 1.0), eps, 1.0)
        p_right = np.clip(rankdata(-col, method="average") / (n + 1.0), eps, 1.0)
        o_left = -np.log(p_left)
        o_right = -np.log(p_right)
        g = float(skew(col)) if np.std(col) > 1e-12 else 0.0
        o_auto = o_right if g >= 0 else o_left
        scores += np.maximum.reduce([o_left, o_right, o_auto])
    return scores


def compare_outlier_detectors(
    raw_interactions: pd.DataFrame,
    items: pd.DataFrame,
    contamination: float = 0.05,
    min_playtime_minutes: int = 30,
    min_user_items: int = 5,
    min_item_users: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run IsolationForest, LOF, and ECOD on ``raw_interactions`` and compare results.

    Returns ``(per_user_scores_df, agreement_df, downstream_metrics_df)``.
    """
    feats = user_features(raw_interactions)
    X_raw = feats[FEATURES].to_numpy(dtype=np.float64)
    X_scaled = StandardScaler().fit_transform(X_raw)
    n_users = len(feats)
    n_flag = max(1, int(round(n_users * contamination)))

    # 1. IsolationForest
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    iso.fit(X_raw)
    if_score = -iso.score_samples(X_raw)
    if_flag = np.zeros(n_users, dtype=bool)
    if_flag[np.argsort(-if_score)[:n_flag]] = True

    # 2. Local Outlier Factor
    n_neighbors = min(20, max(2, n_users - 1))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    lof.fit_predict(X_scaled)
    lof_score = -lof.negative_outlier_factor_
    lof_flag = np.zeros(n_users, dtype=bool)
    lof_flag[np.argsort(-lof_score)[:n_flag]] = True

    # 3. ECOD
    ec_score = ecod_scores(X_raw)
    ec_flag = np.zeros(n_users, dtype=bool)
    ec_flag[np.argsort(-ec_score)[:n_flag]] = True

    out_users = feats.copy()
    out_users["score_iforest"] = if_score
    out_users["flag_iforest"] = if_flag
    out_users["score_lof"] = lof_score
    out_users["flag_lof"] = lof_flag
    out_users["score_ecod"] = ec_score
    out_users["flag_ecod"] = ec_flag

    detectors = {
        "iforest": (if_flag, if_score),
        "lof": (lof_flag, lof_score),
        "ecod": (ec_flag, ec_score),
    }

    # Pairwise Jaccard & Spearman correlation
    agree_rows = []
    names = list(detectors.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fa, sa = detectors[a]
            fb, sb = detectors[b]
            inter = int(np.sum(fa & fb))
            union = int(np.sum(fa | fb))
            corr = float(spearmanr(sa, sb).statistic)
            agree_rows.append(
                {
                    "pair": f"{a}_vs_{b}",
                    "overlap_users": inter,
                    "jaccard": round(inter / union if union > 0 else 0.0, 4),
                    "spearman_r": round(corr if np.isfinite(corr) else 0.0, 4),
                }
            )
    agreement_df = pd.DataFrame(agree_rows)

    # Downstream recommendation quality after removing each detector's flagged accounts
    known_ids = set(items["item_id"].astype(str))
    base_pos = raw_interactions.drop_duplicates(["user_id", "item_id"])
    base_pos = base_pos[base_pos["item_id"].astype(str).isin(known_ids)]
    base_pos = base_pos[base_pos["playtime_forever"] >= min_playtime_minutes]

    metric_rows = []
    variants = [("none", np.zeros(n_users, dtype=bool))] + [(k, v[0]) for k, v in detectors.items()]
    for name, mask in variants:
        bad_users = set(feats.index[mask])
        cleaned = base_pos[~base_pos["user_id"].isin(bad_users)]
        filtered = k_core(cleaned, min_user_items, min_item_users)
        if len(filtered) == 0 or filtered["user_id"].nunique() < 2:
            continue
        split_df = split_per_user(filtered, val_frac=0.1, test_frac=0.2, seed=seed)
        data = InteractionData.from_frame(split_df, items)
        model = ItemKNN(neighbors=50).fit(data.train)
        m = evaluate(model, data.test, (data.train + data.val).tocsr(), ks=(10, 20))
        metric_rows.append(
            {
                "detector": name,
                "flagged_users": int(np.sum(mask)),
                "remaining_users": data.n_users,
                "remaining_interactions": int(len(filtered)),
                "itemknn_ndcg@20": round(float(m["ndcg@20"]), 4),
                "itemknn_recall@20": round(float(m["recall@20"]), 4),
                "itemknn_coverage@20": round(float(m["coverage@20"]), 4),
            }
        )

    return out_users, agreement_df, pd.DataFrame(metric_rows)
