"""LightGCN (He et al., SIGIR 2020) trained with BPR loss.

LightGCN keeps only neighbourhood aggregation from graph convolution: no feature
transforms and no non-linearities. Each layer averages neighbour embeddings over
the user-item graph with symmetric normalisation, and the final embedding is the
mean over layers 0..L.

    E^(l+1) = D^-1/2 A D^-1/2 E^(l),     E = mean(E^(0), ..., E^(L))

Loss for a sampled (user u, owned game i, random game j) triple:

    BPR = -log sigmoid(e_u . e_i - e_u . e_j)  +  reg * ||E^(0)_{u,i,j}||^2 / batch

Two optional augmentations (both off by default, which reproduces the original model):

* Edge dropout (``edge_dropout = p``; DropEdge, the "ED" view of SGL): each epoch the
  graph used for propagation keeps a random 1 - p of the training edges and is
  renormalised. Every training pair is still a BPR positive, so the model also has to
  predict owned games whose edge it did not see. Validation, test and the exported
  vectors always use the full graph. Image-style augmentation (crops, flips, noise) has
  no meaning for an interaction graph; perturbing the graph is the equivalent.
* Popularity negatives (``neg_sampling = "popularity"``): the random game j is drawn
  with probability proportional to count^alpha (word2vec's alpha = 0.75) instead of
  uniformly. Popular games are then pushed down harder, which counters popularity bias.

Design options, for the ablations that test LightGCN's choices (the defaults are
LightGCN; any other value gives a variant):

* ``loss = "bce"``: pointwise binary cross-entropy instead of pairwise BPR, on the same
  triples: -log sigmoid(e_u . e_i) - log(1 - sigmoid(e_u . e_j)).
* ``layer_transform = True``: a learned dim x dim matrix W_l per layer, as in NGCF and
  GCN: E^(l+1) = act(A_hat E^(l) W_l). Not regularised (``reg`` stays on the embeddings).
* ``activation = "leaky_relu"`` (slope 0.2, as in NGCF) after each layer. LightGCN drops
  both, arguing that with ID embeddings as the only input they add nothing but training
  difficulty; these options measure that.
* ``norm = "left"``: random-walk normalisation D^-1 A (each node takes the plain average of
  its neighbours) instead of the symmetric D^-1/2 A D^-1/2.
* ``layer_combine = "last"``: use E^(L) only instead of the mean over layers 0..L.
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


NORMS = ("symmetric", "left")
LOSSES = ("bpr", "bce")
ACTIVATIONS = ("none", "leaky_relu")
LAYER_COMBINES = ("mean", "last")


def normalized_adjacency(train: sp.csr_matrix, norm: str = "symmetric") -> torch.Tensor:
    """Sparse D^-1/2 A D^-1/2 (or D^-1 A for ``norm="left"``) for the graph [[0, R], [R^T, 0]]."""
    n_u, n_i = train.shape
    r = train.tocoo()
    rows = np.concatenate([r.row, r.col + n_u])
    cols = np.concatenate([r.col + n_u, r.row])
    deg = np.bincount(rows, minlength=n_u + n_i).astype(np.float32)
    if norm == "left":  # row i averages its neighbours: 1 / deg(i)
        vals = np.power(deg, -1.0, where=deg > 0, out=np.zeros_like(deg))[rows]
    elif norm == "symmetric":
        d_inv = np.power(deg, -0.5, where=deg > 0, out=np.zeros_like(deg))
        vals = d_inv[rows] * d_inv[cols]
    else:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    idx = torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(vals), (n_u + n_i, n_u + n_i),
                                   check_invariants=False).coalesce()


NEG_SAMPLING = ("uniform", "popularity")


def drop_edges(train: sp.csr_matrix, p: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Keep each edge of ``train`` with probability 1 - p."""
    coo = train.tocoo()
    keep = rng.random(coo.nnz) >= p
    return sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=train.shape)


class LightGCN(EmbeddingRecommender):
    name = "lightgcn"

    def __init__(self, dim=64, layers=3, lr=1e-3, reg=1e-4, epochs=30, batch_size=8192,
                 eval_every=2, patience=3, device="auto", seed=42, edge_dropout=0.0,
                 neg_sampling="uniform", neg_alpha=0.75, loss="bpr", activation="none",
                 layer_transform=False, norm="symmetric", layer_combine="mean"):
        if not 0.0 <= edge_dropout < 1.0:
            raise ValueError(f"edge_dropout must be in [0, 1), got {edge_dropout}")
        if neg_sampling not in NEG_SAMPLING:
            raise ValueError(f"neg_sampling must be one of {NEG_SAMPLING}, got {neg_sampling!r}")
        for name, value, allowed in (("loss", loss, LOSSES), ("activation", activation, ACTIVATIONS),
                                     ("norm", norm, NORMS), ("layer_combine", layer_combine, LAYER_COMBINES)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        self.edge_dropout, self.neg_sampling, self.neg_alpha = edge_dropout, neg_sampling, neg_alpha
        self.loss, self.activation, self.layer_transform = loss, activation, bool(layer_transform)
        self.norm, self.layer_combine = norm, layer_combine
        self.dim, self.layers, self.lr, self.reg = dim, layers, lr, reg
        self.epochs, self.batch_size = epochs, batch_size
        self.eval_every, self.patience = eval_every, patience
        self.device, self.seed = pick_device(device), seed
        self.history: list[dict] = []

    # ------------------------------------------------------------------ #
    def _propagate(self, emb: torch.Tensor, adj: torch.Tensor, weights=None) -> torch.Tensor:
        out, layer = [emb], emb
        for n in range(self.layers):
            layer = torch.sparse.mm(adj, layer)
            if weights is not None:
                layer = layer @ weights[n]
            if self.activation == "leaky_relu":
                layer = torch.nn.functional.leaky_relu(layer, 0.2)
            out.append(layer)
        if self.layer_combine == "last":
            return out[-1]
        return torch.stack(out, 0).mean(0)

    def _loss(self, eu, ei, ej) -> torch.Tensor:
        pos, neg = (eu * ei).sum(1), (eu * ej).sum(1)
        if self.loss == "bce":
            return -(torch.nn.functional.logsigmoid(pos) + torch.nn.functional.logsigmoid(-neg)).mean()
        return -torch.nn.functional.logsigmoid(pos - neg).mean()

    @staticmethod
    def _negatives(rng, n, n_items, cdf):
        if cdf is None:
            return rng.integers(n_items, size=n)
        return np.minimum(np.searchsorted(cdf, rng.random(n), side="right"), n_items - 1)

    def _sample(self, rng, users, items, train, cdf=None):
        """One BPR epoch: every training pair once, each with one random non-owned game."""
        order = rng.permutation(len(users))
        u, i = users[order], items[order]
        j = self._negatives(rng, len(u), train.shape[1], cdf)
        for _ in range(5):  # resample negatives that the user actually owns
            owned = np.asarray(train[u, j]).ravel() > 0
            if not owned.any():
                break
            j[owned] = self._negatives(rng, owned.sum(), train.shape[1], cdf)
        return u, i, j

    def _negative_cdf(self, train):
        """Cumulative sampling distribution for popularity negatives (None = uniform)."""
        if self.neg_sampling == "uniform":
            return None
        weights = np.asarray(train.sum(0)).ravel().astype(np.float64) ** self.neg_alpha
        return np.cumsum(weights) / weights.sum()

    def _export(self, emb, adj, n_u, weights=None):
        with torch.no_grad():
            final = self._propagate(emb, adj, weights).cpu().numpy()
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
        adj = normalized_adjacency(train, self.norm).to(self.device)
        emb = torch.nn.Parameter(torch.empty(n_u + n_i, self.dim, device=self.device))
        torch.nn.init.normal_(emb, std=0.1)
        weights = None
        if self.layer_transform:  # NGCF-style W_l per layer (created after emb, so the default draws are unchanged)
            weights = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.empty(self.dim, self.dim, device=self.device)))
                 for _ in range(self.layers)])
        opt = torch.optim.Adam([emb, *(weights or [])], lr=self.lr)
        coo = train.tocoo()
        users, items = coo.row.astype(np.int64), coo.col.astype(np.int64)
        cdf = self._negative_cdf(train)
        # Separate stream for edge dropout, so p = 0 leaves the sampled pairs exactly as before.
        drop_rng = np.random.default_rng([self.seed, 1])

        best, best_state, bad_rounds = -np.inf, None, 0
        for epoch in range(1, self.epochs + 1):
            t0, total, n_batches = time.time(), 0.0, 0
            u_all, i_all, j_all = self._sample(rng, users, items, train, cdf)
            train_adj = adj
            if self.edge_dropout > 0:
                train_adj = normalized_adjacency(drop_edges(train, self.edge_dropout, drop_rng), self.norm).to(self.device)
            for s in range(0, len(u_all), self.batch_size):
                u = torch.from_numpy(u_all[s:s + self.batch_size]).to(self.device)
                i = torch.from_numpy(i_all[s:s + self.batch_size] + n_u).to(self.device)
                j = torch.from_numpy(j_all[s:s + self.batch_size] + n_u).to(self.device)
                final = self._propagate(emb, train_adj, weights)
                eu, ei, ej = final[u], final[i], final[j]
                rank_loss = self._loss(eu, ei, ej)
                l2 = (emb[u].pow(2).sum() + emb[i].pow(2).sum() + emb[j].pow(2).sum()) / (2 * len(u))
                loss = rank_loss + self.reg * l2
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(rank_loss.detach())
                n_batches += 1

            record = {"epoch": epoch, f"{self.loss}_loss": total / max(n_batches, 1), "seconds": time.time() - t0}
            if evaluate is not None and (epoch % self.eval_every == 0 or epoch == self.epochs):
                self.user_factors, self.item_factors = self._export(emb, adj, n_u, weights)
                metrics = evaluate(self)
                record.update({f"val_{k}": v for k, v in metrics.items()})
                score = metrics[select_metric]
                if score > best:
                    best, bad_rounds = score, 0
                    best_state = (copy.deepcopy(emb.detach()),
                                  None if weights is None else [copy.deepcopy(w.detach()) for w in weights])
                else:
                    bad_rounds += 1
            self.history.append(record)
            if on_epoch is not None:
                on_epoch(epoch, record)
            if bad_rounds >= self.patience:
                break

        final_emb, final_w = best_state if best_state is not None else (emb.detach(), weights)
        self.user_factors, self.item_factors = self._export(final_emb, adj, n_u, final_w)
        self.best_val = best if best_state is not None else None
        return self
