"""Shared fixtures: a small synthetic dataset run through the real pipeline once per session."""
from __future__ import annotations

import pytest

from archetyperec.config import load_config
from archetyperec.data.clean import clean_interactions
from archetyperec.data.dataset import InteractionData
from archetyperec.data.split import split_per_user
from archetyperec.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def synthetic_raw():
    return make_synthetic(n_users=600, n_items=150, n_archetypes=3, n_bots=10, seed=1)


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    return load_config("configs/synthetic.yaml", {
        "artifacts_dir": str(root / "artifacts"),
        "tensorboard_dir": str(root / "runs"),
        "results_dir": str(root / "results"),
        "data.processed_dir": str(root / "processed"),
        "model.epochs": 4,
        "archetypes.k": 3,
    })


@pytest.fixture(scope="session")
def small_data(synthetic_raw, small_cfg):
    raw, items, _ = synthetic_raw
    df, _, _ = clean_interactions(raw, items, small_cfg.data, seed=0)
    df = split_per_user(df, small_cfg.split.val_frac, small_cfg.split.test_frac, small_cfg.split.seed)
    return InteractionData.from_frame(df, items)
