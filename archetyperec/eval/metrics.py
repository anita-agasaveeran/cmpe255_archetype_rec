"""Top-K ranking metrics for implicit feedback, evaluated over the full catalogue.

For each user, every game not already seen in training (and, for the test set,
validation) is ranked; held-out games are the relevant ones.

* recall@k    = hits in top k / number of held-out games
* precision@k = hits in top k / k
* hit@k       = 1 if at least one hit in top k
* ndcg@k      = DCG of the top k / ideal DCG with min(k, #held-out) hits (binary gains)
* mrr         = 1 / rank of the first hit (0 if no hit within max(ks))
* coverage@k  = share of the catalogue that appears in anyone's top k
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..models.base import Recommender


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


def evaluate(model: Recommender, truth: sp.csr_matrix, exclude: sp.csr_matrix,
             ks: list[int], batch_users: int = 2048) -> dict[str, float]:
    """Mean metrics over users with at least one held-out game in ``truth``."""
    ks = sorted(ks)
    kmax = ks[-1]
    users = np.flatnonzero(np.diff(truth.indptr) > 0)
    sums = {f"{m}@{k}": 0.0 for k in ks for m in ("recall", "precision", "hit", "ndcg")}
    sums["mrr"] = 0.0
    shown = {k: np.zeros(truth.shape[1], dtype=bool) for k in ks}
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))

    for s in range(0, len(users), batch_users):
        batch = users[s:s + batch_users]
        scores = np.asarray(model.score(batch), dtype=np.float32)
        ex = exclude[batch].tocoo()
        scores[ex.row, ex.col] = -np.inf
        ranked = top_k(scores, kmax)
        rel = truth[batch]
        hits = np.take_along_axis(rel.toarray() > 0, ranked, 1)  # (b, kmax)
        n_rel = np.diff(rel.indptr)
        first = np.where(hits.any(1), hits.argmax(1) + 1, 0)
        sums["mrr"] += float(np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0).sum())
        for k in ks:
            h = hits[:, :k]
            n_hit = h.sum(1)
            sums[f"recall@{k}"] += float((n_hit / n_rel).sum())
            sums[f"precision@{k}"] += float((n_hit / k).sum())
            sums[f"hit@{k}"] += float((n_hit > 0).sum())
            dcg = (h * discounts[:k]).sum(1)
            idcg = np.cumsum(discounts[:k])[np.minimum(n_rel, k) - 1]
            sums[f"ndcg@{k}"] += float((dcg / idcg).sum())
            shown[k][ranked[:, :k].ravel()] = True

    n = max(len(users), 1)
    out = {name: v / n for name, v in sums.items()}
    for k in ks:
        out[f"coverage@{k}"] = float(shown[k].mean())
    out["n_users"] = float(len(users))
    return out
