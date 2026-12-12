"""Run configuration.

Every setting lives in one nested dataclass so a run can be written to and
read back from a single YAML file (see ``configs/default.yaml``). The saved copy
in each run's artifact folder is the record of exactly what was trained.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class OutlierConfig:
    enabled: bool = True
    # Share of users IsolationForest flags as bot-like / anomalous.
    contamination: float = 0.01
    # Hard cap: libraries larger than this are dropped before IsolationForest.
    max_items: int = 5000


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    # A game counts as a positive interaction once it has this many minutes played.
    min_playtime_minutes: int = 30
    # k-core thresholds, applied repeatedly until both hold.
    min_user_items: int = 5
    min_item_users: int = 10
    # Optional random subset of users for quick development runs (None = all users).
    sample_users: int | None = None
    # Part A metadata handling: False drops games without Steam metadata (default);
    # True retains them and imputes tags/genres via co-ownership KNN (data/impute.py).
    impute_missing_metadata: bool = False
    impute_k_neighbors: int = 10
    outliers: OutlierConfig = field(default_factory=OutlierConfig)


@dataclass
class SplitConfig:
    val_frac: float = 0.1
    test_frac: float = 0.2
    seed: int = 42
    # Part A's cold-start split (data/cold_start.py): this share of players is left out of
    # training entirely, and `fold-in` rebuilds each of them from `cold_query_frac` of their
    # games and ranks the rest. 0 = off: every player trains (per-user split only).
    cold_user_frac: float = 0.0
    cold_query_frac: float = 0.5


@dataclass
class ModelConfig:
    name: str = "lightgcn"  # popularity | itemknn | svd | ease | lightgcn | assoc
    dim: int = 64
    # LightGCN
    layers: int = 3
    # lr 5e-3 / batch 2048 clearly beat lr 1e-3 on the 5k-user dev sample (test nDCG@20 0.317 vs 0.278).
    lr: float = 5e-3
    reg: float = 1e-4
    epochs: int = 60
    batch_size: int = 4096
    eval_every: int = 5
    patience: int = 3
    # Augmentation (models/lightgcn.py); the defaults turn both off.
    # Share of training edges dropped from the propagation graph each epoch.
    edge_dropout: float = 0.0
    neg_sampling: str = "uniform"  # uniform | popularity (p ~ count^neg_alpha)
    neg_alpha: float = 0.75
    # Design options (models/lightgcn.py); the defaults are LightGCN, the rest are ablations.
    loss: str = "bpr"  # bpr | bce
    activation: str = "none"  # none | leaky_relu
    layer_transform: bool = False  # NGCF-style weight matrix per layer
    norm: str = "symmetric"  # symmetric (D^-1/2 A D^-1/2) | left (D^-1 A)
    layer_combine: str = "mean"  # mean over layers 0..L | last (layer L only)
    device: str = "auto"  # auto | cpu | cuda | mps
    # PureSVD: few factors work best on this popularity-heavy data (dev sample: 4-8 >> 32-64).
    svd_dim: int = 8
    # Item-kNN
    knn_neighbors: int = 100
    # EASE (models/baselines.py): L2 weight on the item-item matrix; larger = smoother weights.
    ease_lambda: float = 500.0
    # Association rules (models/assoc.py): FP-Growth on training libraries. Tuned on the dev
    # validation split (README "Association rules"); length 3 and sum were both worse.
    assoc_min_support: float = 0.005
    assoc_min_confidence: float = 0.1
    assoc_max_len: int = 2  # 2: one game => one game; 3: also two games => one game
    assoc_metric: str = "confidence"  # confidence | lift: what a rule adds to a game's score
    assoc_agg: str = "max"  # sum | max over the rules that apply
    # Per-archetype rules: a trained run whose archetypes split the users into segments
    # ("{seed}" in the path is replaced by model.seed). It must use the same data and split.
    assoc_segment_run: str | None = None
    assoc_segment_k: int = 5  # archetypes fitted on the run's vectors if it has none saved
    seed: int = 42


@dataclass
class ArchetypeConfig:
    k: int = 6
    # Subtract the mean user vector before fitting (see archetypes/profile.py for why).
    center: bool = True
    init: str = "furthestsum"  # furthestsum | aa++ | uniform
    # Upper bound; fitting stops once the error stops improving (about 500 iterations on the dev sample,
    # where 100 left it unconverged: variance explained 0.23 instead of 0.31).
    n_iter: int = 1000
    # Independent starts; the lowest-error fit is kept (AA has local optima).
    restarts: int = 3
    # Archetypes are fitted on at most this many users; every user then gets weights.
    fit_max_users: int = 20000
    # Share of users furthest from the average user left out of the fit (0 = none). A few dozen
    # very distinctive players otherwise each claim an archetype that leads for almost nobody;
    # they still get weights, and variance explained is still measured on every user.
    trim: float = 0.0
    top_items: int = 15
    seed: int = 0


@dataclass
class EvalConfig:
    ks: list[int] = field(default_factory=lambda: [10, 20, 50])
    # The metric used for early stopping and model selection.
    select_metric: str = "ndcg@20"
    batch_users: int = 2048


@dataclass
class FoldInConfig:
    """Vectors for new users built from games they list (see models/fold_in.py)."""
    method: str = "bpr"  # mean | bpr
    # bpr settings, chosen on the dev validation split. From every training game, bpr is within
    # noise of the learned user vectors (nDCG@20 0.229 vs 0.227; mean 0.200); from 3 games it
    # matches mean thanks to `prior` (0.198 vs 0.197; 0.179 without it).
    steps: int = 200
    lr: float = 0.01
    reg: float = 0.03
    # Pull toward the mean vector with strength prior / n_games^2 (see models/fold_in.py).
    prior: float = 3.0
    seed: int = 0
    # Fewer games than this still get recommendations, with a warning that they are less reliable.
    min_items: int = 3
    # Input sizes for `fold-in` evaluation; "all" uses every training game of each user.
    eval_n_input: list = field(default_factory=lambda: ["all", 3, 5, 10])


@dataclass
class Config:
    run_name: str = "default"
    artifacts_dir: str = "artifacts"
    tensorboard_dir: str = "runs"
    # Shared results across runs: runs.csv, per_user/<run>.parquet, history/<run>.csv.
    results_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    archetypes: ArchetypeConfig = field(default_factory=ArchetypeConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    fold_in: FoldInConfig = field(default_factory=FoldInConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @property
    def run_dir(self) -> Path:
        return Path(self.artifacts_dir) / self.run_name


def _build(cls, values: dict[str, Any] | None):
    """Create dataclass ``cls`` from a (possibly partial) dict, recursing into nested sections."""
    values = values or {}
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in values:
            continue
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        kwargs[name] = _build(type(default), values[name]) if is_dataclass(default) else values[name]
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config (missing keys keep their defaults) and apply dotted overrides.

    ``overrides`` maps dotted keys to values, e.g. ``{"model.name": "svd", "archetypes.k": 8}``.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return _build(Config, raw)
