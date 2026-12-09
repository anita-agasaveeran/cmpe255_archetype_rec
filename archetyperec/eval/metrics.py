"""Top-K ranking metrics for implicit feedback, evaluated over the full catalogue.

For each user, every game not already seen in training (and, for the test set,
validation) is ranked; held-out games are the relevant ones.

* recall@k    = hits in top k / number of held-out games
* precision@k = hits in top k / k
* hit@k       = 1 if at least one hit in top k
* ndcg@k      = DCG of the top k / ideal DCG with min(k, #held-out) hits (binary gains)
* mrr         = 1 / rank of the first hit (0 if no hit within max(ks))
* coverage@k  = share of the catalogue that appears in anyone's top k

``evaluate`` returns the means over users. ``evaluate_per_user`` also returns one row
per user with the same metrics (their means are exactly the aggregate numbers), so
results can be split by user group, bootstrapped or tested for significance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..models.base import Recommender


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


def _rank_and_score(model: Recommender, truth: sp.csr_matrix, exclude: sp.csr_matrix, ks: list[int],
                    batch_users: int, keep_ranked: bool):
    """Rank the catalogue for every user with held-out games and score each user.

    Returns the evaluated user indices, a dict of per-user metric arrays (keys as in
    ``evaluate``), per-K coverage, and the top-max(ks) item indices per user when
    ``keep_ranked`` is set (otherwise None).
    """
    ks = sorted(ks)
    kmax = ks[-1]
    users = np.flatnonzero(np.diff(truth.indptr) > 0)
    n = len(users)
    cols = {f"{m}@{k}": np.zeros(n) for k in ks for m in ("recall", "precision", "hit", "ndcg")}
    cols["mrr"] = np.zeros(n)
    first_hit = np.zeros(n, dtype=np.int32)
    ranked_all = np.zeros((n, min(kmax, truth.shape[1])), dtype=np.int32) if keep_ranked else None
    shown = {k: np.zeros(truth.shape[1], dtype=bool) for k in ks}
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))

    for s in range(0, n, batch_users):
        rows = slice(s, s + batch_users)
        batch = users[rows]
        scores = np.asarray(model.score(batch), dtype=np.float32)
        ex = exclude[batch].tocoo()
        scores[ex.row, ex.col] = -np.inf
        ranked = top_k(scores, kmax)
        if keep_ranked:
            ranked_all[rows] = ranked
        rel = truth[batch]
        hits = np.take_along_axis(rel.toarray() > 0, ranked, 1)  # (b, kmax)
        n_rel = np.diff(rel.indptr)
        first = np.where(hits.any(1), hits.argmax(1) + 1, 0)
        first_hit[rows] = first
        cols["mrr"][rows] = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
        for k in ks:
            h = hits[:, :k]
            n_hit = h.sum(1)
            cols[f"recall@{k}"][rows] = n_hit / n_rel
            cols[f"precision@{k}"][rows] = n_hit / k
            cols[f"hit@{k}"][rows] = n_hit > 0
            dcg = (h * discounts[:k]).sum(1)
            idcg = np.cumsum(discounts[:k])[np.minimum(n_rel, k) - 1]
            cols[f"ndcg@{k}"][rows] = dcg / idcg
            shown[k][ranked[:, :k].ravel()] = True

    coverage = {f"coverage@{k}": float(shown[k].mean()) for k in ks}
    cols["first_hit_rank"] = first_hit
    return users, cols, coverage, ranked_all


def _means(users: np.ndarray, cols: dict, coverage: dict) -> dict[str, float]:
    out = {name: float(v.mean()) if len(users) else 0.0
           for name, v in cols.items() if name != "first_hit_rank"}
    out.update(coverage)
    out["n_users"] = float(len(users))
    return out


def evaluate(model: Recommender, truth: sp.csr_matrix, exclude: sp.csr_matrix,
             ks: list[int], batch_users: int = 2048) -> dict[str, float]:
    """Mean metrics over users with at least one held-out game in ``truth``."""
    users, cols, coverage, _ = _rank_and_score(model, truth, exclude, ks, batch_users, keep_ranked=False)
    return _means(users, cols, coverage)


def evaluate_per_user(model: Recommender, truth: sp.csr_matrix, exclude: sp.csr_matrix,
                      ks: list[int], batch_users: int = 2048,
                      top_items: bool = True) -> tuple[dict[str, float], pd.DataFrame]:
    """Like ``evaluate``, plus a table with one row per evaluated user.

    Columns: ``user_index``, ``n_seen`` (games excluded from ranking, i.e. the user's
    known library), ``n_heldout``, ``first_hit_rank`` (1-based, 0 = no hit within
    max(ks)), ``mrr``, ``recall@k``, ``precision@k``, ``hit@k``, ``ndcg@k`` for each k,
    and, with ``top_items``, the list of the top max(ks) recommended item indices,
    best first. The column means equal the aggregate metrics.
    """
    users, cols, coverage, ranked = _rank_and_score(model, truth, exclude, ks, batch_users,
                                                    keep_ranked=top_items)
    table = pd.DataFrame({
        "user_index": users.astype(np.int32),
        "n_seen": np.diff(exclude.indptr)[users].astype(np.int32),
        "n_heldout": np.diff(truth.indptr)[users].astype(np.int32),
        "first_hit_rank": cols["first_hit_rank"],
        "mrr": cols["mrr"],
        **{name: v for name, v in cols.items() if "@" in name},
    })
    for name in table.columns:
        if name.startswith("hit@"):
            table[name] = table[name].astype(np.int8)
    if top_items:
        table["top_items"] = list(ranked)
    return _means(users, cols, coverage), table
