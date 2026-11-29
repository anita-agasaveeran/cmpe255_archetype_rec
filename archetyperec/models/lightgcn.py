"""LightGCN (He et al., SIGIR 2020) trained with BPR loss.

LightGCN keeps only neighbourhood aggregation from graph convolution: no feature
transforms and no non-linearities. Each layer averages neighbour embeddings over
the user-item graph with symmetric normalisation, and the final embedding is the
mean over layers 0..L.

    E^(l+1) = D^-1/2 A D^-1/2 E^(l),     E = mean(E^(0), ..., E^(L))

Loss for a sampled (user u, owned game i, random game j) triple:

    BPR = -log sigmoid(e_u . e_i - e_u . e_j)  +  reg * ||E^(0)_{u,i,j}||^2 / batch
"""
from __future__ import annotations

import copy
import time

import numpy as np
import scipy.sparse as sp
import torch

from .base import EmbeddingRecommender, EpochCallback


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def normalized_adjacency(train: sp.csr_matrix) -> torch.Tensor:
    """Sparse D^-1/2 A D^-1/2 for the bipartite graph [[0, R], [R^T, 0]]."""
    n_u, n_i = train.shape
    r = train.tocoo()
    rows = np.concatenate([r.row, r.col + n_u])
    cols = np.concatenate([r.col + n_u, r.row])
    deg = np.bincount(rows, minlength=n_u + n_i).astype(np.float32)
    d_inv = np.power(deg, -0.5, where=deg > 0, out=np.zeros_like(deg))
    vals = d_inv[rows] * d_inv[cols]
    idx = torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(vals), (n_u + n_i, n_u + n_i),
                                   check_invariants=False).coalesce()


class LightGCN(EmbeddingRecommender):
    name = "lightgcn"

    def __init__(self, dim=64, layers=3, lr=1e-3, reg=1e-4, epochs=30, batch_size=8192,
                 eval_every=2, patience=3, device="auto", seed=42):
        self.dim, self.layers, self.lr, self.reg = dim, layers, lr, reg
        self.epochs, self.batch_size = epochs, batch_size
        self.eval_every, self.patience = eval_every, patience
        self.device, self.seed = pick_device(device), seed
        self.history: list[dict] = []

    # ------------------------------------------------------------------ #
    def _propagate(self, emb: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        out, layer = [emb], emb
        for _ in range(self.layers):
            layer = torch.sparse.mm(adj, layer)
            out.append(layer)
        return torch.stack(out, 0).mean(0)

    def _sample(self, rng, users, items, train):
        """One BPR epoch: every training pair once, each with one random non-owned game."""
        order = rng.permutation(len(users))
        u, i = users[order], items[order]
        j = rng.integers(train.shape[1], size=len(u))
        for _ in range(5):  # resample negatives that the user actually owns
            owned = np.asarray(train[u, j]).ravel() > 0
            if not owned.any():
                break
            j[owned] = rng.integers(train.shape[1], size=owned.sum())
        return u, i, j

    def _export(self, emb, adj, n_u):
        with torch.no_grad():
            final = self._propagate(emb, adj).cpu().numpy()
        return final[:n_u].astype(np.float32), final[n_u:].astype(np.float32)

    # ------------------------------------------------------------------ #
    def fit(self, train, val=None, evaluate=None, on_epoch: EpochCallback | None = None,
            select_metric: str = "ndcg@20", **kwargs):
        """Train with BPR. ``evaluate(model) -> metrics`` drives early stopping when given."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_u, n_i = train.shape
        name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else self.device.type
        print(f"[lightgcn] training on {self.device} ({name}): {n_u} users, {n_i} items, {train.nnz} interactions",
              flush=True)
        adj = normalized_adjacency(train).to(self.device)
        emb = torch.nn.Parameter(torch.empty(n_u + n_i, self.dim, device=self.device))
        torch.nn.init.normal_(emb, std=0.1)
        opt = torch.optim.Adam([emb], lr=self.lr)
        coo = train.tocoo()
        users, items = coo.row.astype(np.int64), coo.col.astype(np.int64)

        best, best_state, bad_rounds = -np.inf, None, 0
        for epoch in range(1, self.epochs + 1):
            t0, total, n_batches = time.time(), 0.0, 0
            u_all, i_all, j_all = self._sample(rng, users, items, train)
            for s in range(0, len(u_all), self.batch_size):
                u = torch.from_numpy(u_all[s:s + self.batch_size]).to(self.device)
                i = torch.from_numpy(i_all[s:s + self.batch_size] + n_u).to(self.device)
                j = torch.from_numpy(j_all[s:s + self.batch_size] + n_u).to(self.device)
                final = self._propagate(emb, adj)
                eu, ei, ej = final[u], final[i], final[j]
                bpr = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
                l2 = (emb[u].pow(2).sum() + emb[i].pow(2).sum() + emb[j].pow(2).sum()) / (2 * len(u))
                loss = bpr + self.reg * l2
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(bpr.detach())
                n_batches += 1

            record = {"epoch": epoch, "bpr_loss": total / max(n_batches, 1), "seconds": time.time() - t0}
            if evaluate is not None and (epoch % self.eval_every == 0 or epoch == self.epochs):
                self.user_factors, self.item_factors = self._export(emb, adj, n_u)
                metrics = evaluate(self)
                record.update({f"val_{k}": v for k, v in metrics.items()})
                score = metrics[select_metric]
                if score > best:
                    best, best_state, bad_rounds = score, copy.deepcopy(emb.detach()), 0
                else:
                    bad_rounds += 1
            self.history.append(record)
            if on_epoch is not None:
                on_epoch(epoch, record)
            if bad_rounds >= self.patience:
                break

        final_emb = best_state if best_state is not None else emb.detach()
        self.user_factors, self.item_factors = self._export(final_emb, adj, n_u)
        self.best_val = best if best_state is not None else None
        return self
