"""Diversity re-ranking with maximal marginal relevance (MMR; Carbonell and Goldstein, 1998).

For each player, the top ``n_candidates`` games by the base model's score are re-ordered
greedily: the next game is the candidate with the highest

    (1 - diversity) * relevance(i) - diversity * max_{j already picked} sim(i, j)

where relevance is the base score rescaled to [0, 1] within the player's candidates.
``diversity = 0`` keeps the base order exactly; larger values trade relevance for lists of
less similar games. Only the top ``depth`` positions are re-ordered; games past them keep
their base order below. Two similarities:

* ``vectors`` (default): cosine similarity of the model's game vectors, i.e. games played by
  the same people. Lists end up spanning more audiences, which pushes out popular games: on
  the served model, diversity 0.3 raises catalogue coverage from 36% to 43% at no measurable
  accuracy cost.
* ``tags``: Jaccard similarity of the two games' tag sets (genres and Steam tags). Lists
  end up spanning more kinds of game, as a player would describe them, but popularity
  barely moves.

``intra_list_distance`` measures diversity with tags. It is what ``tags`` optimizes, so for
that setting it rises by construction; catalogue coverage and the share of very popular
games are measured independently of both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import Recommender


def mmr_order(relevance: np.ndarray, valid: np.ndarray, sims: np.ndarray, diversity: float,
              depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedy MMR picks for a batch of players.

    ``relevance``: (b, c) in [0, 1]; ``valid``: (b, c), False for candidates that may not be
    picked; ``sims``: (b, c, c) pairwise similarities of each player's candidates.
    Returns the (b, min(depth, c)) candidate columns in pick order, and a mask of the same
    shape that is False where a player ran out of valid candidates.
    """
    b, c = relevance.shape
    depth = min(depth, c)
    rel = np.where(valid, relevance, 0.0)
    max_sim = np.zeros((b, c), dtype=np.float32)
    open_ = valid.copy()
    rows = np.arange(b)
    order = np.empty((b, depth), dtype=np.int64)
    ok = np.empty((b, depth), dtype=bool)
    for t in range(depth):
        gain = (1.0 - diversity) * rel - (diversity * max_sim if t else 0.0)
        gain = np.where(open_, gain, -np.inf)
        pick = gain.argmax(1)
        order[:, t] = pick
        ok[:, t] = open_[rows, pick]
        open_[rows, pick] = False
        max_sim = np.maximum(max_sim, sims[rows, pick])
    return order, ok


def jaccard(cand: np.ndarray, tags: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """(b, c, c) Jaccard similarity of the tag sets of each player's candidates.

    ``cand``: (b, c) game indices; ``tags``: dense binary (n_games, n_tags); ``sizes``: tags per game.
    """
    t = tags[cand]  # (b, c, n_tags)
    inter = np.einsum("bct,bet->bce", t, t)
    union = sizes[cand][:, :, None] + sizes[cand][:, None, :] - inter
    return inter / np.maximum(union, 1.0)


SIMILARITIES = ("vectors", "tags")


class MMRReranker(Recommender):
    """A ``Recommender`` whose top ``depth`` games per player are MMR re-ranked.

    Give ``item_factors`` (the model's game vectors) for ``similarity="vectors"``, or
    ``tags`` (the binary game x tag matrix from ``tag_sets``) for ``similarity="tags"``. ``exclude``
    holds the games a player may not be shown (as passed to ``evaluate``): candidates are
    drawn from the rest, so re-ranking never wastes a slot on them.
    """

    name = "mmr"

    def __init__(self, base: Recommender, exclude: sp.csr_matrix, *, similarity: str = "vectors",
                 tags: sp.csr_matrix | None = None, item_factors: np.ndarray | None = None,
                 diversity: float = 0.3, n_candidates: int = 100, depth: int = 50, chunk: int = 256):
        if not 0.0 <= diversity <= 1.0:
            raise ValueError("diversity must be between 0 and 1")
        if similarity not in SIMILARITIES:
            raise ValueError(f"similarity must be one of {SIMILARITIES}, got {similarity!r}")
        self.base, self.exclude, self.similarity = base, exclude, similarity
        self.diversity, self.n_candidates, self.depth, self.chunk = diversity, n_candidates, depth, chunk
        if similarity == "tags":
            if tags is None:
                raise ValueError("similarity='tags' needs tags")
            self.tags = tags.toarray().astype(np.float32)
            self.sizes = self.tags.sum(1)
        else:
            if item_factors is None:
                raise ValueError("similarity='vectors' needs item_factors")
            v = np.asarray(item_factors, dtype=np.float32)
            self.unit = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def _sims(self, cand: np.ndarray) -> np.ndarray:
        if self.similarity == "tags":
            return jaccard(cand, self.tags, self.sizes)
        vecs = self.unit[cand]  # (b, c, d)
        return np.einsum("bcd,bed->bce", vecs, vecs)

    def fit(self, train, val=None, **kwargs):
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        scores = np.array(self.base.score(users), dtype=np.float64)
        ex = self.exclude[users].tocoo()
        scores[ex.row, ex.col] = -np.inf
        if self.diversity == 0.0:
            return scores
        c = min(self.n_candidates, scores.shape[1])
        cand = np.argpartition(-scores, c - 1, axis=1)[:, :c]
        s = np.take_along_axis(scores, cand, 1)
        finite = np.isfinite(s)
        lo = np.where(finite, s, np.inf).min(1, keepdims=True)
        hi = np.where(finite, s, -np.inf).max(1, keepdims=True)
        rel = np.where(finite, (s - lo) / np.maximum(hi - lo, 1e-9), 0.0)
        parts = [mmr_order(rel[s:s + self.chunk], finite[s:s + self.chunk],
                           self._sims(cand[s:s + self.chunk]), self.diversity, self.depth)
                 for s in range(0, len(cand), self.chunk)]
        order = np.concatenate([p[0] for p in parts])
        ok = np.concatenate([p[1] for p in parts])
        picks = np.take_along_axis(cand, order, 1)
        # Re-ranked games score just above the player's best base score, in pick order. Small
        # steps above a finite maximum keep the order exact (a huge constant would not: in
        # float32, 1e9 - 1 == 1e9).
        top = np.where(np.isfinite(scores), scores, -np.inf).max(1, keepdims=True)
        top = np.where(np.isfinite(top), top, 0.0)
        rows = np.repeat(np.arange(len(users)), order.shape[1]).reshape(order.shape)
        steps = np.broadcast_to(order.shape[1] - np.arange(order.shape[1]), order.shape)
        scores[rows[ok], picks[ok]] = (top + steps)[ok]
        return scores


def tag_sets(items: pd.DataFrame) -> sp.csr_matrix:
    """Binary game x tag matrix from the ``genres`` and ``tags`` columns."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, (genres, tags) in enumerate(zip(items["genres"], items["tags"])):
        for t in set(map(str, genres)) | set(map(str, tags)):
            rows.append(i)
            cols.append(vocab.setdefault(t, len(vocab)))
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(items), len(vocab)))


def intra_list_distance(lists: np.ndarray, tags: sp.csr_matrix, batch: int = 1024) -> np.ndarray:
    """Mean pairwise Jaccard distance of the tag sets in each list (1 = no shared tags).

    ``lists``: (n, k) game indices. Returns one value per list.
    """
    n, k = lists.shape
    if k < 2:
        return np.zeros(n)
    dense = tags.toarray()
    sizes = dense.sum(1)
    iu = np.triu_indices(k, 1)
    out = np.empty(n)
    for s in range(0, n, batch):
        idx = lists[s:s + batch]
        t = dense[idx]  # (b, k, n_tags)
        inter = np.einsum("bkt,bjt->bkj", t, t)[:, iu[0], iu[1]]
        union = sizes[idx][:, iu[0]] + sizes[idx][:, iu[1]] - inter
        out[s:s + batch] = (1.0 - inter / np.maximum(union, 1)).mean(1)
    return out
