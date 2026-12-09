"""Non-neural baselines: popularity, item-kNN (co-occurrence), PureSVD and EASE."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .base import EmbeddingRecommender, Recommender


class Popularity(Recommender):
    """Recommend the most-owned games to everyone. The floor every model must beat."""

    name = "popularity"

    def fit(self, train, val=None, **kwargs):
        self.counts = np.asarray(train.sum(0)).ravel().astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self.counts, (len(users), 1))


class ItemKNN(Recommender):
    """Cosine item-item similarity on co-ownership, keeping the top ``neighbors`` per item.

    This is the association-style baseline ("people who own X also own Y").
    """

    name = "itemknn"

    def __init__(self, neighbors: int = 100):
        self.neighbors = neighbors

    def fit(self, train, val=None, **kwargs):
        x = normalize(train.T.tocsr().astype(np.float32), norm="l2", axis=1)  # items x users
        sim = (x @ x.T).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()
        self.sim = self._top_k(sim, self.neighbors)
        self.train = train
        return self

    @staticmethod
    def _top_k(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for r in range(m.shape[0]):
            start, end = m.indptr[r], m.indptr[r + 1]
            if end == start:
                continue
            d, c = m.data[start:end], m.indices[start:end]
            if len(d) > k:
                keep = np.argpartition(-d, k)[:k]
                d, c = d[keep], c[keep]
            rows.append(np.full(len(d), r)), cols.append(c), vals.append(d)
        if not rows:
            return sp.csr_matrix(m.shape, dtype=np.float32)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape)

    def score(self, users):
        return np.asarray((self.train[users] @ self.sim).todense(), dtype=np.float32)


class PureSVD(EmbeddingRecommender):
    """Truncated SVD of the binary matrix (Cremonesi et al., 2010): X ~ U S V^T.

    User vector = U S, item vector = V, so score = U S V^T is the low-rank reconstruction.
    """

    name = "svd"

    def __init__(self, dim: int = 64, seed: int = 42):
        self.dim, self.seed = dim, seed

    def fit(self, train, val=None, **kwargs):
        dim = min(self.dim, min(train.shape) - 1)
        svd = TruncatedSVD(n_components=dim, algorithm="randomized", n_iter=7, random_state=self.seed)
        self.user_factors = svd.fit_transform(train).astype(np.float32)  # U S
        self.item_factors = svd.components_.T.astype(np.float32)  # V
        self.explained_variance_ratio = svd.explained_variance_ratio_
        return self


class EASE(Recommender):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019): a closed-form item-item model.

    Learns a game x game weight matrix B that rebuilds each library from the other games
    in it, ``min ||X - X B||^2 + lam ||B||^2`` with ``diag(B) = 0`` (a game may not predict
    itself). The solution is ``P = (X^T X + lam I)^-1``, ``B_ij = -P_ij / P_jj``, and a
    player's scores are ``x_u B``. Unlike item-kNN's cosine similarities, the weights are
    fitted jointly, so two games that are always owned together do not both count fully.
    One dense inverse of an n_items x n_items matrix (4,800 games on the full data: a few
    seconds, about 180 MB in float64).
    """

    name = "ease"

    def __init__(self, lam: float = 500.0):
        self.lam = lam

    def fit(self, train, val=None, **kwargs):
        x = sp.csr_matrix(train, dtype=np.float64)
        gram = (x.T @ x).toarray()
        gram[np.diag_indices_from(gram)] += self.lam
        p = np.linalg.inv(gram)
        b = p / -np.diag(p)  # column j divided by -P_jj
        b[np.diag_indices_from(b)] = 0.0
        self.B = b.astype(np.float32)
        self.train = train
        return self

    def score(self, users):
        return np.asarray(self.train[users] @ self.B, dtype=np.float32)
