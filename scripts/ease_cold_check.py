"""EASE vs BPR fold-in on the held-out (cold-start) players of a cold-split run.

EASE is fitted on the run's own training players (same split, same games), and a new
player is scored as their given games times B. BPR fold-in uses the tuned settings
(configs/default.yaml). Paired bootstrap over players, test nDCG@20.

    python scripts/ease_cold_check.py > results/ease_cold_check.txt

Needs the cold-start run (README "New users"):
    python -m archetyperec train --set run_name=lightgcn_cold split.cold_user_frac=0.1
"""
import copy

import numpy as np
import pandas as pd

from archetyperec.config import load_config
from archetyperec.data.dataset import load_processed
from archetyperec.eval.metrics import evaluate_per_user
from archetyperec.models.baselines import EASE, ItemKNN, Popularity
from archetyperec.models.fold_in import FoldInRecommender
from archetyperec.pipeline import keep_at_most

run = "artifacts/lightgcn_cold"
cfg = load_config(f"{run}/config.yaml")
V = np.load(f"{run}/embeddings.npz")["item_factors"]
data = load_processed(cfg.data.processed_dir, cfg.split)
cold = data.cold
ease = EASE(lam=300.0).fit(data.train)
pop = Popularity().fit(data.train)
knn = ItemKNN(neighbors=cfg.model.knn_neighbors).fit(data.train)
bpr_kw = dict(steps=400, lr=0.011, reg=0.026, prior=1.3, seed=0)
rng = np.random.default_rng(0)
ks = cfg.eval.ks


def per_user(rec):
    return evaluate_per_user(rec, cold.target, cold.query, ks, top_items=False)[1].set_index("user_index")


def ci(d):
    boots = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
    return d.mean(), *np.percentile(boots, [2.5, 97.5])


rows = []
for n in ["all", 3, 5, 10]:
    x = cold.query if n == "all" else keep_at_most(cold.query, n, 0)
    e = copy.copy(ease); e.train = x
    k = copy.copy(knn); k.train = x
    tables = {"popularity": per_user(pop), "itemknn": per_user(k), "ease": per_user(e),
              "bpr": per_user(FoldInRecommender(V, x, "bpr", **bpr_kw))}
    row = {"n_input": str(n), **{m: t["ndcg@20"].mean() for m, t in tables.items()}}
    for m in ("bpr", "itemknn"):
        d = (tables["ease"]["ndcg@20"] - tables[m]["ndcg@20"]).to_numpy()
        mean, lo, hi = ci(d)
        row[f"ease-{m}"] = f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    row["ease recall@20"] = tables["ease"]["recall@20"].mean()
    row["bpr recall@20"] = tables["bpr"]["recall@20"].mean()
    rows.append(row)

out = pd.DataFrame(rows)
print(out.round(4).to_string(index=False))
