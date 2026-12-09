"""Player archetypes on top of a trained embedding model.

Archetypal analysis is run on the *centred* user vectors (the average user is
subtracted first). The fit is unaffected by the shift (archetypes are convex mixes
of users and weights sum to 1, so A moves with the data; the dev ablation gives
variance explained 0.306 either way), but the descriptions are: uncentred, every
archetype also contains the average player, so their game scores correlate at 0.54
and their top-15 lists overlap by about 30% (centred: 0.05 and none). Each archetype is a
convex mix of real users that sits on the edge of the data cloud (an extreme "pure"
taste), and each user is described by weights over the archetypes that sum to 1:

    u - mean  ~=  s_u @ A        (s_u >= 0, sum(s_u) = 1)

Because scores are dot products with item vectors, an archetype can be read off
directly: the games with the highest a_k . v_i are what sets a "pure" member of
that archetype apart from the average player. Moving a user's weights from s_u to w shifts the user
vector by (w - s_u) @ A, which keeps the part of the user that the archetypes
do not explain and re-ranks the games.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import ArchetypeConfig
from . import aa


@dataclass
class ArchetypeModel:
    archetypes: np.ndarray  # A, (K, d) in (centred) user-embedding space
    weights: np.ndarray  # S, (n_users, K), rows sum to 1
    variance_explained: float
    descriptions: list[dict] = field(default_factory=list)
    center: np.ndarray | None = None  # mean user vector subtracted before fitting (None = not centred)

    @property
    def k(self) -> int:
        return self.archetypes.shape[0]

    def remix(self, user_vec: np.ndarray, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Move a user vector from mixture ``current`` to mixture ``target``."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (self.k,) or (target < 0).any() or target.sum() <= 0:
            raise ValueError(f"target must be {self.k} non-negative weights with a positive sum")
        target = target / target.sum()
        return (user_vec + (target - current) @ self.archetypes).astype(np.float32)


def _tag_lift(top_idx: np.ndarray, items: pd.DataFrame, n_tags: int = 6) -> list[dict]:
    """Tags over-represented in an archetype's top games compared with the whole catalogue."""
    def count(rows):
        c = Counter()
        for tags in rows:
            c.update(set(list(tags) if tags is not None else []))
        return c

    overall = count(items["tags"])
    top = count(items["tags"].iloc[top_idx])
    n_all, n_top = len(items), len(top_idx)
    out = []
    for tag, n in top.items():
        if n < 2:
            continue
        lift = (n / n_top) / (overall[tag] / n_all)
        out.append({"tag": tag, "share": round(n / n_top, 3), "lift": round(lift, 2)})
    out.sort(key=lambda d: (d["lift"] * d["share"]), reverse=True)
    return out[:n_tags]


def describe(model: ArchetypeModel, item_factors: np.ndarray, items: pd.DataFrame,
             top_items: int = 15, pool: int = 100) -> list[dict]:
    dominant = model.weights.argmax(1)
    scores = model.archetypes @ item_factors.T  # (K, n_items)
    descriptions = []
    for k in range(model.k):
        order = np.argsort(-scores[k])
        top = order[:top_items]
        descriptions.append({
            "archetype": k,
            "label": f"Archetype {k + 1}",  # replaced by a human or LLM-written name later
            "share_dominant": round(float((dominant == k).mean()), 4),
            "mean_weight": round(float(model.weights[:, k].mean()), 4),
            "top_items": [
                {"item_index": int(i), "item_id": str(items.item_id.iloc[i]), "title": str(items.title.iloc[i])}
                for i in top
            ],
            "top_tags": _tag_lift(order[:pool], items),
        })
    return descriptions


def summarize(model: ArchetypeModel, item_factors: np.ndarray, top_items: int = 15) -> dict:
    """Numbers for choosing K. Variance explained always grows with K, so it is paired with
    how distinct the archetypes are: two archetypes whose game scores correlate highly (or
    share most of their top games) recommend nearly the same lists and are one archetype."""
    scores = model.archetypes.astype(np.float64) @ item_factors.T.astype(np.float64)
    shares = np.bincount(model.weights.argmax(1), minlength=model.k) / len(model.weights)
    out = {"k": model.k, "variance_explained": round(model.variance_explained, 4),
           "min_share": round(float(shares.min()), 4), "max_share": round(float(shares.max()), 4)}
    if model.k < 2:
        return {**out, "max_score_corr": None, "max_top_overlap": None, "closest_pair": None}
    corr = np.corrcoef(scores)
    tops = [set(np.argsort(-row)[:top_items]) for row in scores]
    overlap = np.array([[len(a & b) / top_items for b in tops] for a in tops])
    np.fill_diagonal(corr, -np.inf)
    np.fill_diagonal(overlap, -np.inf)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    return {**out, "max_score_corr": round(float(corr[i, j]), 3),
            "max_top_overlap": round(float(overlap.max()), 3),
            "closest_pair": f"{min(i, j) + 1}-{max(i, j) + 1}"}


def fit_archetypes(user_factors: np.ndarray, item_factors: np.ndarray, items: pd.DataFrame,
                   cfg: ArchetypeConfig) -> ArchetypeModel:
    """Fit K archetypes on (a sample of) user vectors, then weight every user."""
    rng = np.random.default_rng(cfg.seed)
    X = user_factors.astype(np.float64)
    center = X.mean(0) if cfg.center else None
    if center is not None:
        X = X - center
    if not 0.0 <= cfg.trim < 1.0:
        raise ValueError(f"archetypes.trim must be in [0, 1), got {cfg.trim}")
    fit_idx = np.arange(len(X))
    if cfg.trim > 0:
        dist = np.linalg.norm(X - X.mean(0), axis=1)
        fit_idx = np.flatnonzero(dist <= np.quantile(dist, 1.0 - cfg.trim))
    if len(fit_idx) > cfg.fit_max_users:
        fit_idx = np.sort(rng.choice(fit_idx, cfg.fit_max_users, replace=False))
    fits = [aa.fit_aa(X[fit_idx], cfg.k, init=cfg.init, n_iter=cfg.n_iter, seed=cfg.seed + r)
            for r in range(max(cfg.restarts, 1))]
    A = min(fits, key=lambda f: f["rss"])["A"]
    S = aa.solve_weights(X, A, iters=200)
    rss = float(np.sum((X - S @ A) ** 2))
    model = ArchetypeModel(archetypes=A.astype(np.float32), weights=S.astype(np.float32),
                           variance_explained=float(aa.variance_explained(X, rss)),
                           center=None if center is None else center.astype(np.float32))
    model.descriptions = describe(model, item_factors, items, top_items=cfg.top_items)
    return model
