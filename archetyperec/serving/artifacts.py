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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..archetypes.profile import ArchetypeModel
from ..config import Config
from ..data.dataset import InteractionData
from ..eval.metrics import top_k
from ..models.base import EmbeddingRecommender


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
        return cls(emb["user_factors"], emb["item_factors"], ids["user_ids"], ids["item_ids"],
                   sp.load_npz(run_dir / "seen.npz").tocsr(), pd.read_parquet(run_dir / "items.parquet"),
                   arche, metrics)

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

    def recommend(self, user_id: str, k: int = 10) -> list[dict]:
        u = self.user_index(user_id)
        return self._rank(self.user_factors[u], self.seen[u].indices, k)

    def user_archetypes(self, user_id: str) -> list[dict]:
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        w = self.archetypes.weights[self.user_index(user_id)]
        return [{"archetype": int(k), "label": self.archetypes.descriptions[k]["label"], "weight": float(w[k])}
                for k in np.argsort(-w)]

    def remix(self, user_id: str, weights: list[float], k: int = 10) -> list[dict]:
        if self.archetypes is None:
            raise RuntimeError("this run has no archetypes")
        u = self.user_index(user_id)
        vec = self.archetypes.remix(self.user_factors[u], self.archetypes.weights[u], np.asarray(weights))
        return self._rank(vec, self.seen[u].indices, k)

    def similar_items(self, item_id: str, k: int = 10) -> list[dict]:
        i = self.item_index(item_id)
        v = self.item_factors
        norms = np.linalg.norm(v, axis=1) + 1e-9
        sims = (v @ v[i]) / (norms * norms[i])
        sims[i] = -np.inf
        idx = top_k(sims[None, :].astype(np.float32), k)[0]
        return [{**self.item_info(int(j)), "similarity": float(sims[j])} for j in idx]
