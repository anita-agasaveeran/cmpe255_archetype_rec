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
    """
    out_dir = Path(out_dir)
    df = pd.read_parquet(out_dir / "interactions.parquet")
    items = pd.read_parquet(out_dir / "items.parquet")
    if split is not None:
        from .split import split_per_user

        df = split_per_user(df.drop(columns="split"), split.val_frac, split.test_frac, split.seed)
    return InteractionData.from_frame(df, items)
