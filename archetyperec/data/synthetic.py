"""Synthetic Steam-like data with planted archetypes.

Used by the tests and for a smoke run before the real data is downloaded.
Each archetype prefers a few genres; each user is a Dirichlet mix of archetypes,
so a correct pipeline should recover archetypes that line up with those genres.
A handful of bot-like users (huge libraries, almost no playtime) are added so
the outlier filter has something to catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GENRES = ["Action", "RPG", "Strategy", "Simulation", "Puzzle", "Sports", "Horror", "Racing"]


def make_synthetic(
    n_users: int = 1500,
    n_items: int = 400,
    n_archetypes: int = 4,
    items_per_user: tuple[int, int] = (8, 40),
    n_bots: int = 15,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (interactions, items, true_user_mixtures)."""
    rng = np.random.default_rng(seed)
    item_genre = rng.integers(len(GENRES), size=n_items)
    items = pd.DataFrame({
        "item_id": [str(1000 + i) for i in range(n_items)],
        "title": [f"Game {i} ({GENRES[g]})" for i, g in enumerate(item_genre)],
        "genres": [[GENRES[g]] for g in item_genre],
        "tags": [[GENRES[g], "Singleplayer" if rng.random() < 0.6 else "Multiplayer"] for g in item_genre],
        "developer": [f"Studio {i % 37}" for i in range(n_items)],
        "publisher": [f"Publisher {i % 11}" for i in range(n_items)],
        "price": np.round(rng.choice([0.0, 4.99, 9.99, 19.99, 59.99], size=n_items), 2),
        "release_date": [f"20{10 + i % 15}-01-01" for i in range(n_items)],
    })

    # Each archetype puts most of its mass on two genres.
    genre_pref = np.full((n_archetypes, len(GENRES)), 0.02)
    for a in range(n_archetypes):
        genre_pref[a, [(2 * a) % len(GENRES), (2 * a + 1) % len(GENRES)]] = 1.0
    item_pop = rng.pareto(1.5, size=n_items) + 1.0  # long-tail popularity
    arche_item = genre_pref[:, item_genre] * item_pop  # (K, n_items)
    arche_item /= arche_item.sum(1, keepdims=True)

    mixtures = rng.dirichlet(np.full(n_archetypes, 0.3), size=n_users)
    rows = []
    for u in range(n_users):
        p = mixtures[u] @ arche_item
        n = int(rng.integers(*items_per_user))
        chosen = rng.choice(n_items, size=min(n, n_items), replace=False, p=p)
        play = rng.lognormal(mean=6.0, sigma=1.5, size=len(chosen)).astype(int)
        for i, t in zip(chosen, play):
            rows.append((f"user_{u}", items.item_id[i], int(t), int(t * rng.random() * 0.05)))

    for b in range(n_bots):  # bot-like: owns a large chunk of the catalogue, plays ~nothing
        chosen = rng.choice(n_items, size=int(n_items * 0.6), replace=False)
        for i in chosen:
            rows.append((f"bot_{b}", items.item_id[i], int(rng.integers(30, 40)), 0))

    interactions = pd.DataFrame(rows, columns=["user_id", "item_id", "playtime_forever", "playtime_2weeks"])
    return interactions, items, mixtures
