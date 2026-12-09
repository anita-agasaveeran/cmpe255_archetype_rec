"""Index the split interaction table into sparse user x item matrices."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class InteractionData:
    user_ids: np.ndarray  # raw id per user index
    item_ids: np.ndarray  # raw id per item index
    train: sp.csr_matrix  # binary, n_users x n_items
    val: sp.csr_matrix
    test: sp.csr_matrix
    items: pd.DataFrame  # metadata, row i describes item index i
    cold: "ColdUsers | None" = None  # players held out of training (split.cold_user_frac > 0)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def all_seen(self) -> sp.csr_matrix:
        return ((self.train + self.val + self.test) > 0).astype(np.float32).tocsr()

    @classmethod
    def from_frame(cls, df: pd.DataFrame, items: pd.DataFrame) -> "InteractionData":
        user_ids = np.sort(df.user_id.unique())
        item_ids = np.sort(df.item_id.unique())
        u_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
        i_index = pd.Series(np.arange(len(item_ids)), index=item_ids)
        rows = u_index[df.user_id].to_numpy()
        cols = i_index[df.item_id].to_numpy()
        shape = (len(user_ids), len(item_ids))

        def mat(mask):
            m = sp.csr_matrix((np.ones(mask.sum(), dtype=np.float32), (rows[mask], cols[mask])), shape=shape)
            m.sum_duplicates()
            m.data[:] = 1.0
            return m

        split = df.split.to_numpy()
        meta = items.set_index("item_id").reindex(item_ids).reset_index()
        return cls(user_ids, item_ids, mat(split == "train"), mat(split == "val"), mat(split == "test"), meta)


@dataclass
class ColdUsers:
    """Players left out of training entirely (Part A's cold-start split, ``data/cold_start.py``).

    Rows are cold players, columns the warm data's item indices. ``query`` holds the games a
    player "tells" the model, ``target`` the hidden games to recommend. Games that no training
    player has have no vector and can never be recommended, so they are dropped (``dropped``).
    """
    user_ids: np.ndarray
    query: sp.csr_matrix
    target: sp.csr_matrix
    dropped: int

    @classmethod
    def from_frame(cls, df: pd.DataFrame, item_ids: np.ndarray) -> "ColdUsers":
        user_ids = np.sort(df.user_id.unique())
        known = df.item_id.isin(item_ids).to_numpy()
        kept = df[known]
        rows = pd.Series(np.arange(len(user_ids)), index=user_ids)[kept.user_id].to_numpy()
        cols = pd.Series(np.arange(len(item_ids)), index=item_ids)[kept.item_id].to_numpy()
        split = kept.split.to_numpy()
        shape = (len(user_ids), len(item_ids))

        def mat(mask):
            m = sp.csr_matrix((np.ones(mask.sum(), dtype=np.float32), (rows[mask], cols[mask])), shape=shape)
            m.sum_duplicates()
            m.data[:] = 1.0
            return m

        return cls(user_ids, mat(split == "cold_query"), mat(split == "cold_target"), int((~known).sum()))


def save_processed(df: pd.DataFrame, items: pd.DataFrame, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "interactions.parquet", index=False)
    items[items.item_id.isin(set(df.item_id))].to_parquet(out_dir / "items.parquet", index=False)


def load_processed(out_dir: str | Path, split=None) -> InteractionData:
    """The prepared data, with the split saved by ``prepare``, or a new one from ``split``.

    ``split`` (a ``SplitConfig``) re-splits the cleaned interactions in memory. The split is
    deterministic, so the seed used by ``prepare`` gives back exactly the saved split; the
    ablation runner uses other seeds, and evaluating one of its runs needs that run's split.
    With ``split.cold_user_frac > 0`` that share of players is held out whole (Part A's
    cold-start split): the returned data holds only the other players, and ``data.cold`` the
    held-out ones.
    """
    out_dir = Path(out_dir)
    df = pd.read_parquet(out_dir / "interactions.parquet")
    items = pd.read_parquet(out_dir / "items.parquet")
    if split is None:
        return InteractionData.from_frame(df, items)
    df = df.drop(columns="split")
    if split.cold_user_frac > 0:
        from .cold_start import split_cold_start_users

        df = split_cold_start_users(df, split.cold_user_frac, split.cold_query_frac, split.val_frac,
                                    split.test_frac, split.seed)
        is_cold = df.split.isin(["cold_query", "cold_target"]).to_numpy()
        data = InteractionData.from_frame(df[~is_cold], items)
        data.cold = ColdUsers.from_frame(df[is_cold], data.item_ids)
        return data
    from .split import split_per_user

    return InteractionData.from_frame(split_per_user(df, split.val_frac, split.test_frac, split.seed), items)
