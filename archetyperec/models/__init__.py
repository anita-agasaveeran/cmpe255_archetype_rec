"""Model registry: build any recommender by name from a ``ModelConfig``."""
from __future__ import annotations

from ..config import ModelConfig
from .base import EmbeddingRecommender, Recommender
from .baselines import ItemKNN, Popularity, PureSVD

MODEL_NAMES = ("popularity", "itemknn", "svd", "lightgcn")


def build_model(cfg: ModelConfig) -> Recommender:
    if cfg.name == "popularity":
        return Popularity()
    if cfg.name == "itemknn":
        return ItemKNN(neighbors=cfg.knn_neighbors)
    if cfg.name == "svd":
        return PureSVD(dim=cfg.svd_dim, seed=cfg.seed)
    if cfg.name == "lightgcn":
        from .lightgcn import LightGCN  # imports torch only when needed

        return LightGCN(dim=cfg.dim, layers=cfg.layers, lr=cfg.lr, reg=cfg.reg, epochs=cfg.epochs,
                        batch_size=cfg.batch_size, eval_every=cfg.eval_every, patience=cfg.patience,
                        device=cfg.device, seed=cfg.seed, edge_dropout=cfg.edge_dropout,
                        neg_sampling=cfg.neg_sampling, neg_alpha=cfg.neg_alpha, loss=cfg.loss,
                        activation=cfg.activation, layer_transform=cfg.layer_transform, norm=cfg.norm,
                        layer_combine=cfg.layer_combine)
    raise ValueError(f"Unknown model {cfg.name!r}; choose from {MODEL_NAMES}")


__all__ = ["Recommender", "EmbeddingRecommender", "build_model", "MODEL_NAMES"]
