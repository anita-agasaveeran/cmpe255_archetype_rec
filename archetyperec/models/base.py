"""Common interface for every recommender in the project."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import scipy.sparse as sp

# Called by iterative models after each validation pass: (epoch, metrics) -> None
EpochCallback = Callable[[int, dict], None]


class Recommender(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train: sp.csr_matrix, val: sp.csr_matrix | None = None, **kwargs) -> "Recommender":
        """Learn from the binary user x item training matrix."""

    @abstractmethod
    def score(self, users: np.ndarray) -> np.ndarray:
        """Return a dense (len(users), n_items) array of scores; higher = more relevant."""


class EmbeddingRecommender(Recommender):
    """A model whose score is a dot product of user and item vectors.

    Only these models are served and explained with archetypes, because a user's
    vector can be rebuilt as a mix of archetype vectors.
    """

    user_factors: np.ndarray  # (n_users, d)
    item_factors: np.ndarray  # (n_items, d)

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_factors[users] @ self.item_factors.T
