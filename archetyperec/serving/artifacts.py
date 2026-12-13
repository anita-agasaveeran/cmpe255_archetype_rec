"""Save a trained run to disk and load it back for serving.

A run folder holds everything inference needs, with no torch dependency:

    config.yaml        exact settings used
    metrics.json       validation history, test metrics, data report
    embeddings.npz     user_factors, item_factors
    ids.npz            raw user_id / item_id per index
    seen.npz           every known (user, item) pair, excluded from recommendations
    archetypes.npz     archetype vectors A and user weights S
    archetypes.json    archetype descriptions (top games, over-represented tags)
    items.parquet      game metadata, row i = item index i
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..archetypes import aa
from ..archetypes.profile import ArchetypeModel
from ..config import Config, FoldInConfig, load_config
from ..data.dataset import InteractionData
from ..eval.metrics import top_k
from ..models.base import EmbeddingRecommender
from ..models.fold_in import FOLD_IN_METHODS, fold_in


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_run(run_dir: str | Path, cfg: Config, model: EmbeddingRecommender, data: InteractionData,
             archetypes: ArchetypeModel | None, metrics: dict) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))
    np.savez_compressed(run_dir / "embeddings.npz", user_factors=model.user_factors, item_factors=model.item_factors)
    np.savez_compressed(run_dir / "ids.npz", user_ids=data.user_ids.astype(str), item_ids=data.item_ids.astype(str))
    sp.save_npz(run_dir / "seen.npz", data.all_seen)
    data.items.to_parquet(run_dir / "items.parquet", index=False)
    if archetypes is not None:
        save_archetypes(run_dir, archetypes)
    return run_dir


def save_archetypes(run_dir: str | Path, archetypes: ArchetypeModel, stem: str = "archetypes") -> None:
    """Write ``<stem>.npz`` (vectors and user weights) and ``<stem>.json`` (descriptions)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    extra = {} if archetypes.center is None else {"center": archetypes.center}
    np.savez_compressed(run_dir / f"{stem}.npz", A=archetypes.archetypes, S=archetypes.weights,
                        variance_explained=archetypes.variance_explained, **extra)
    (run_dir / f"{stem}.json").write_text(json.dumps(archetypes.descriptions, indent=2, default=_json_default))


class UnknownItemsError(KeyError):
    """Some of the given item IDs are not in the model's catalogue; ``item_ids`` lists them."""

    def __init__(self, item_ids: list[str]):
        self.item_ids = item_ids
        super().__init__(f"unknown items: {item_ids}")


@dataclass
class ServingModel:
    """Read-only recommender loaded from a run folder."""

    user_factors: np.ndarray
    item_factors: np.ndarray
    user_ids: np.ndarray
    item_ids: np.ndarray
    seen: sp.csr_matrix
    items: pd.DataFrame
    archetypes: ArchetypeModel | None
    metrics: dict
    fold_in_cfg: FoldInConfig = field(default_factory=FoldInConfig)

    def __post_init__(self):
        self._user_index = {u: i for i, u in enumerate(self.user_ids)}
        self._item_index = {it: i for i, it in enumerate(self.item_ids)}

    @classmethod
    def load(cls, run_dir: str | Path) -> "ServingModel":
        run_dir = Path(run_dir)
        emb = np.load(run_dir / "embeddings.npz")
        ids = np.load(run_dir / "ids.npz")
        arche = None
        if (run_dir / "archetypes.npz").exists():
            a = np.load(run_dir / "archetypes.npz")
            desc = json.loads((run_dir / "archetypes.json").read_text())
            arche = ArchetypeModel(a["A"], a["S"], float(a["variance_explained"]), desc,
                                   a["center"] if "center" in a.files else None)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        # Runs saved before fold-in existed have no fold_in section and get the defaults.
        fold_in_cfg = load_config(run_dir / "config.yaml").fold_in if (run_dir / "config.yaml").exists() \
            else FoldInConfig()
        return cls(emb["user_factors"], emb["item_factors"], ids["user_ids"], ids["item_ids"],
                   sp.load_npz(run_dir / "seen.npz").tocsr(), pd.read_parquet(run_dir / "items.parquet"),
                   arche, metrics, fold_in_cfg)

    # ------------------------------------------------------------------ #
    def user_index(self, user_id: str) -> int:
        if user_id not in self._user_index:
            raise KeyError(f"unknown user {user_id!r}")
        return self._user_index[user_id]

    def item_index(self, item_id: str) -> int:
        if item_id not in self._item_index:
            raise KeyError(f"unknown item {item_id!r}")
        return self._item_index[item_id]

    def item_info(self, idx: int) -> dict:
        row = self.items.iloc[idx]
        tags = row.get("tags")
        genres = row.get("genres")
        price = row.get("price")
        return {
            "item_id": str(self.item_ids[idx]),
            "title": str(row.get("title", "")),
            "genres": [str(g) for g in genres] if genres is not None else [],
            "tags": [str(t) for t in tags][:8] if tags is not None else [],
            "price": None if price is None or pd.isna(price) else float(price),
        }

    def _rank(self, user_vec: np.ndarray, exclude: np.ndarray, k: int) -> list[dict]:
        scores = (self.item_factors @ user_vec).astype(np.float32)
        scores[exclude] = -np.inf
        idx = top_k(scores[None, :], k)[0]
        return [{**self.item_info(int(i)), "score": float(scores[i])} for i in idx]

    def explain(self, user_vec: np.ndarray, weights: np.ndarray, items: list[dict]) -> list[dict]:
        """Add an ``explanation`` to each recommended item: where its score comes from.

        A player's vector is the average player plus their archetype mix plus what the mix
        leaves out: ``x = c + w @ A + r``. The score of game ``v`` is linear in ``x``, so it
        splits exactly into ``v.c`` (``average_player``: what any player would get, so
        broadly liked games score high), ``w_k (v.a_k)`` for each archetype (``archetypes``,
        largest first, with the player's weight) and ``v.r`` (``other``: the player's taste
        that the archetypes don't capture). The parts add up to ``score``. ``main_archetype``
        is the archetype adding the most, or None if none adds anything.

        On the served full-data model (top 10 of 2,000 players, 4 samples), the average
        player gives about three quarters of a score (mean share 0.74), and the archetypes a
        median of about 40% of the rest (0.40 to 0.42); scripts/explanation_share.py.
        """
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        a = self.archetypes
        A = a.archetypes.astype(np.float64)
        w = np.asarray(weights, dtype=np.float64)
        center = np.zeros(A.shape[1]) if a.center is None else a.center.astype(np.float64)
        other = np.asarray(user_vec, dtype=np.float64) - center - w @ A
        out = []
        for item in items:
            v = self.item_factors[self._item_index[item["item_id"]]].astype(np.float64)
            contrib = w * (A @ v)
            order = np.argsort(-contrib)
            parts = [{"archetype": int(k), "label": a.descriptions[k]["label"], "weight": float(w[k]),
                      "contribution": float(contrib[k])} for k in order]
            main = int(order[0]) if contrib[order[0]] > 0 else None
            out.append({**item, "explanation": {"average_player": float(v @ center), "archetypes": parts,
                                                "other": float(v @ other), "main_archetype": main}})
        return out

    def recommend(self, user_id: str, k: int = 10, explain: bool = False) -> list[dict]:
        """Top ``k`` unseen games for a training player; ``explain`` adds each score's breakdown."""
        u = self.user_index(user_id)
        items = self._rank(self.user_factors[u], self.seen[u].indices, k)
        if not explain:
            return items
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        return self.explain(self.user_factors[u], self.archetypes.weights[u], items)

    def _format_weights(self, w: np.ndarray) -> list[dict]:
        return [{"archetype": int(k), "label": self.archetypes.descriptions[k]["label"], "weight": float(w[k])}
                for k in np.argsort(-w)]

    def user_archetypes(self, user_id: str) -> list[dict]:
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        return self._format_weights(self.archetypes.weights[self.user_index(user_id)])

    def remix(self, user_id: str, weights: list[float], k: int = 10, explain: bool = False) -> list[dict]:
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        u = self.user_index(user_id)
        vec = self.archetypes.remix(self.user_factors[u], self.archetypes.weights[u], np.asarray(weights))
        items = self._rank(vec, self.seen[u].indices, k)
        if not explain:
            return items
        target = np.asarray(weights, dtype=np.float64)
        return self.explain(vec, target / target.sum(), items)

    # ---------------------------- new users ---------------------------- #
    def fold_in_items(self, item_ids: list[str], method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Vector for a visitor who plays ``item_ids``, and the item indices it was built from.

        Duplicates are dropped. Raises ``UnknownItemsError`` (a ``KeyError``) listing every
        unknown ID, and ``ValueError`` for an empty list or an unknown method.
        """
        cfg = self.fold_in_cfg
        method = method or cfg.method
        if method not in FOLD_IN_METHODS:
            raise ValueError(f"unknown fold-in method {method!r}; choose from {list(FOLD_IN_METHODS)}")
        ids = list(dict.fromkeys(str(i) for i in item_ids))
        if not ids:
            raise ValueError("give at least one item ID")
        unknown = [i for i in ids if i not in self._item_index]
        if unknown:
            raise UnknownItemsError(unknown)
        idx = np.array([self._item_index[i] for i in ids], dtype=np.int64)
        row = sp.csr_matrix((np.ones(len(idx), dtype=np.float32), (np.zeros(len(idx), dtype=np.int64), idx)),
                            shape=(1, len(self.item_ids)))
        kwargs = {"steps": cfg.steps, "lr": cfg.lr, "reg": cfg.reg, "prior": cfg.prior, "seed": cfg.seed} \
            if method == "bpr" else {}
        return fold_in(self.item_factors, row, method, **kwargs)[0], idx

    def _fold_in_weights(self, vec: np.ndarray) -> np.ndarray:
        x = vec.astype(np.float64)
        if self.archetypes.center is not None:
            x = x - self.archetypes.center
        return aa.solve_weights(x[None, :], self.archetypes.archetypes.astype(np.float64), iters=200)[0]

    def _fold_in_response(self, items: list[dict], n_input: int, weights: np.ndarray | None) -> dict:
        out = {"items": items, "n_input": n_input,
               "archetypes": None if weights is None else self._format_weights(weights), "warning": None}
        if n_input < self.fold_in_cfg.min_items:
            out["warning"] = (f"only {n_input} game(s) given; recommendations are more reliable with at least "
                              f"{self.fold_in_cfg.min_items}")
        return out

    def recommend_for_items(self, item_ids: list[str], k: int = 10, method: str | None = None,
                            explain: bool = False) -> dict:
        """Recommendations for a new visitor from the games they play.

        Returns ``items`` (the same dicts as ``recommend``, never one of the given games),
        ``archetypes`` (their weights, as ``user_archetypes``; None if the run has no
        archetypes), ``n_input`` (distinct games used) and ``warning`` (None, or a note
        when fewer than ``fold_in.min_items`` games were given). ``explain`` adds each
        score's breakdown, as in ``explain``.
        """
        vec, idx = self.fold_in_items(item_ids, method)
        weights = None if self.archetypes is None else self._fold_in_weights(vec)
        items = self._rank(vec, idx, k)
        if explain:
            if weights is None:
                raise RuntimeError("this run has no archetypes")
            items = self.explain(vec, weights, items)
        return self._fold_in_response(items, len(idx), weights)

    def remix_for_items(self, item_ids: list[str], weights: list[float], k: int = 10,
                        method: str | None = None, explain: bool = False) -> dict:
        """``recommend_for_items`` re-ranked with new archetype weights (as ``remix``)."""
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        vec, idx = self.fold_in_items(item_ids, method)
        current = self._fold_in_weights(vec)
        remixed = self.archetypes.remix(vec, current.astype(np.float32), np.asarray(weights))
        target = np.asarray(weights, dtype=np.float64)
        items = self._rank(remixed, idx, k)
        if explain:
            items = self.explain(remixed, target / target.sum(), items)
        return self._fold_in_response(items, len(idx), target / target.sum())

    def similar_items(self, item_id: str, k: int = 10) -> list[dict]:
        i = self.item_index(item_id)
        v = self.item_factors
        norms = np.linalg.norm(v, axis=1) + 1e-9
        sims = (v @ v[i]) / (norms * norms[i])
        sims[i] = -np.inf
        idx = top_k(sims[None, :].astype(np.float32), k)[0]
        return [{**self.item_info(int(j)), "similarity": float(sims[j])} for j in idx]
