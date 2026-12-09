"""Vectors for users the model never trained on ("fold-in").

A trained embedding model only has vectors for its training users. A new visitor
who lists a few games they play gets a vector built from those games' item
vectors, with the item vectors kept fixed. NumPy only, so serving needs no torch.

* ``mean``: the average of the chosen games' vectors. One step of neighbourhood
  averaging, much like a single LightGCN propagation; instant and deterministic.
* ``bpr``: start from ``mean`` (u0) and run a few hundred Adam steps on the same
  BPR loss the model was trained with, moving only the new user's vector:

      (1/n) sum_{i in P} -log sigmoid(u . v_i - u . v_j)  +  reg/2 ||u||^2  +  prior/(2 n^2) ||u - u0||^2

  with n = |P| chosen games and a fresh uniform random game j for each at every
  step. The last term keeps a visitor who names only a few games close to ``mean``:
  without it, BPR on 3 games overfits them and ranks below plain popularity (dev
  sample), while it fades quickly enough not to hold back a full library.

Every function takes a sparse ``inputs`` matrix with one row per new user and a 1
for each chosen game, so one call folds in a single visitor or a whole test set.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import EmbeddingRecommender

FOLD_IN_METHODS = ("mean", "bpr")


def _rows(inputs: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    inputs = sp.csr_matrix(inputs)
    counts = np.diff(inputs.indptr)
    return inputs, counts


def fold_in_mean(item_factors: np.ndarray, inputs: sp.csr_matrix) -> np.ndarray:
    """Average of each row's chosen item vectors (zeros for an empty row)."""
    inputs, counts = _rows(inputs)
    binary = sp.csr_matrix((np.ones_like(inputs.data, dtype=np.float64), inputs.indices, inputs.indptr),
                           shape=inputs.shape)
    summed = np.asarray(binary @ item_factors.astype(np.float64))
    return (summed / np.maximum(counts, 1)[:, None]).astype(np.float32)


def fold_in_bpr(item_factors: np.ndarray, inputs: sp.csr_matrix, steps: int = 200, lr: float = 0.01,
                reg: float = 0.03, prior: float = 3.0, seed: int = 0) -> np.ndarray:
    """BPR fold-in with fixed item vectors, all rows optimised at once (see module docstring)."""
    inputs, counts = _rows(inputs)
    V = item_factors.astype(np.float64)
    n_items = V.shape[0]
    U = fold_in_mean(item_factors, inputs).astype(np.float64)
    U0 = U.copy()
    anchor = (prior / np.maximum(counts, 1) ** 2)[:, None]
    nonempty = counts > 0
    if steps <= 0 or not nonempty.any():
        return U.astype(np.float32)

    rows = np.repeat(np.arange(inputs.shape[0]), counts)  # one entry per (user, chosen game) pair
    pos = inputs.indices.astype(np.int64)
    weight = (1.0 / counts[rows])[:, None]  # average the loss over each user's games
    starts = inputs.indptr[:-1][nonempty]
    rng = np.random.default_rng(seed)
    m, v = np.zeros_like(U), np.zeros_like(U)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        neg = rng.integers(n_items, size=len(pos))
        diff = V[pos] - V[neg]
        x = np.einsum("ij,ij->i", U[rows], diff)
        coef = -weight * (1.0 - 1.0 / (1.0 + np.exp(-x)))[:, None]  # d/dx of -log sigmoid(x)
        grad = reg * U + anchor * (U - U0)
        grad[nonempty] += np.add.reduceat(coef * diff, starts, axis=0)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        U -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    U[~nonempty] = 0.0
    return U.astype(np.float32)


def fold_in(item_factors: np.ndarray, inputs: sp.csr_matrix, method: str = "mean", **kwargs) -> np.ndarray:
    """User vectors for the rows of ``inputs`` by ``method`` (``mean`` or ``bpr``)."""
    if method == "mean":
        return fold_in_mean(item_factors, inputs)
    if method == "bpr":
        return fold_in_bpr(item_factors, inputs, **kwargs)
    raise ValueError(f"unknown fold-in method {method!r}; choose from {FOLD_IN_METHODS}")


class FoldInRecommender(EmbeddingRecommender):
    """A trained model's item vectors with every user's vector rebuilt from ``inputs``.

    Used to evaluate fold-in with the usual metrics: row u of ``inputs`` is what user u
    "tells" the model, and their learned vector is ignored.
    """

    def __init__(self, item_factors: np.ndarray, inputs: sp.csr_matrix, method: str = "mean", **kwargs):
        self.name = f"fold_in_{method}"
        self.item_factors = item_factors
        self.user_factors = fold_in(item_factors, inputs, method, **kwargs)

    def fit(self, train, val=None, **kwargs):
        return self
