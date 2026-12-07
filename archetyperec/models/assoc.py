"""Association-rule recommender (frequent-pattern mining with FP-Growth).

Each user's training library is a transaction. FP-Growth (mlxtend) mines the itemsets
owned by at least ``min_support`` of the users, up to ``max_len`` games, and every rule
A => {b} with confidence >= ``min_confidence`` is kept (single-game consequents only):

    support(A => b)    = share of users owning A and b
    confidence(A => b) = support(A u {b}) / support(A)       "owners of A who also own b"
    lift(A => b)       = confidence(A => b) / support(b)      "> 1: more than b's base rate"

A game b is scored for a user by the rules whose left side A the user owns entirely:
the sum (``agg="sum"``) or the maximum (``agg="max"``) of their confidence or lift
(``metric``). Games no rule reaches are ranked by popularity (a tie-break 1e-6 times
smaller than any rule score), so every user gets a full list.

Rules of length 2 (one game => one game) are close to item-kNN on co-ownership; length 3
adds pairs of games as evidence ("you own A and B; players who own both usually play C").

**Per-archetype rules** (``segments``): users are grouped by their dominant archetype
from a trained run (cluster, then mine within each segment), rules are mined separately
in each group, and each user is scored with their own group's rules. Support and
confidence are then relative to the group.

The rule behind a recommendation is an explanation in itself; ``top_rule`` returns it,
and ``rules`` (a DataFrame) is saved with the run as ``rules.parquet``.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import Recommender

METRICS = ("confidence", "lift")
AGGREGATIONS = ("sum", "max")


def mine_rules(train: sp.csr_matrix, min_support: float, min_confidence: float, max_len: int) -> pd.DataFrame:
    """Rules A => {b} from the rows of ``train``: antecedent (tuple of item indices), consequent, metrics."""
    from mlxtend.frequent_patterns import association_rules, fpgrowth

    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    n = train.shape[0]
    if n == 0:
        return pd.DataFrame(columns=cols)
    support = np.asarray(train.sum(0)).ravel() / n
    keep = np.flatnonzero(support >= min_support)  # only frequent games can be in a frequent itemset
    if len(keep) < 2:
        return pd.DataFrame(columns=cols)
    x = (train[:, keep] > 0).astype(bool)
    # String column names: mlxtend refuses sparse frames with integer names not starting at 0.
    frame = pd.DataFrame.sparse.from_spmatrix(x, columns=[str(i) for i in keep])
    itemsets = fpgrowth(frame, min_support=min_support, use_colnames=True, max_len=max_len)
    if itemsets.itemsets.map(len).max() < 2:
        return pd.DataFrame(columns=cols)
    rules = association_rules(itemsets, num_itemsets=n, metric="confidence", min_threshold=min_confidence,
                              return_metrics=["support", "confidence", "lift"])
    rules = rules[rules.consequents.map(len) == 1]
    return pd.DataFrame({
        "antecedent": [tuple(sorted(int(i) for i in a)) for a in rules.antecedents],
        "consequent": [int(next(iter(c))) for c in rules.consequents],
        "support": rules.support.to_numpy(float),
        "confidence": rules.confidence.to_numpy(float),
        "lift": rules.lift.to_numpy(float),
    }, columns=cols).reset_index(drop=True)


class _RuleScorer:
    """Rules of one segment, laid out for fast scoring of many users at once."""

    def __init__(self, rules: pd.DataFrame, n_items: int, metric: str):
        self.rules, self.n_items = rules, n_items
        antecedents = sorted(set(rules.antecedent))
        self.antecedents = antecedents
        index = {a: k for k, a in enumerate(antecedents)}
        self.rule_ante = np.array([index[a] for a in rules.antecedent], dtype=np.int64)
        self.rule_cons = rules.consequent.to_numpy(np.int64)
        self.rule_value = rules[metric].to_numpy(np.float64)
        # antecedent -> rule incidence, and antecedent x consequent values (summed) for agg="sum"
        self.ante_rule = sp.csr_matrix((np.ones(len(rules)), (self.rule_ante, np.arange(len(rules)))),
                                       shape=(len(antecedents), len(rules)))
        self.ante_item = sp.csr_matrix((self.rule_value, (self.rule_ante, self.rule_cons)),
                                       shape=(len(antecedents), n_items))
        self.first = np.array([a[0] for a in antecedents], dtype=np.int64)
        self.second = np.array([a[1] if len(a) > 1 else a[0] for a in antecedents], dtype=np.int64)

    def owns(self, x: sp.csr_matrix) -> sp.csr_matrix:
        """(users x antecedents) 1 where the user owns every game of the antecedent (at most 2 games)."""
        if not self.antecedents:
            return sp.csr_matrix((x.shape[0], 0))
        if max(len(a) for a in self.antecedents) > 2:
            raise ValueError("antecedents of more than 2 games are not supported (max_len <= 3)")
        x = x.tocsc()
        return x[:, self.first].multiply(x[:, self.second]).tocsr()

    def score(self, x: sp.csr_matrix, agg: str) -> np.ndarray:
        owns = self.owns(x)
        if agg == "sum":
            return np.asarray((owns @ self.ante_item).todense(), dtype=np.float64)
        out = np.zeros((x.shape[0], self.n_items))
        hits = (owns @ self.ante_rule).tocoo()  # (user, rule) for every rule that applies
        np.maximum.at(out, (hits.row, self.rule_cons[hits.col]), self.rule_value[hits.col])
        return out


class AssociationRules(Recommender):
    name = "assoc"

    def __init__(self, min_support=0.005, min_confidence=0.1, max_len=2, metric="confidence", agg="max",
                 segment_run: str | None = None, segment_k: int = 5, segments: np.ndarray | None = None,
                 verbose=True):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        if agg not in AGGREGATIONS:
            raise ValueError(f"agg must be one of {AGGREGATIONS}, got {agg!r}")
        if max_len not in (2, 3):
            raise ValueError(f"max_len must be 2 or 3, got {max_len}")
        self.min_support, self.min_confidence, self.max_len = min_support, min_confidence, max_len
        self.metric, self.agg, self.verbose = metric, agg, verbose
        # Segments come from a trained run's archetypes (segment_run), or are given directly.
        self.segment_run, self.segment_k, self.segments = segment_run, segment_k, segments

    def fit(self, train, val=None, **kwargs):
        t0 = time.time()
        n_users, n_items = train.shape
        self.train = train.tocsr()
        counts = np.asarray(train.sum(0)).ravel().astype(np.float64)
        self.tiebreak = 1e-6 * counts / max(counts.max(), 1)
        if self.segments is None and self.segment_run:
            self.segments = archetype_segments(self.segment_run, n_users, self.segment_k)
        if self.segments is not None and len(self.segments) != n_users:
            raise ValueError(f"segments has {len(self.segments)} users, the training matrix {n_users}")
        segments = np.zeros(n_users, dtype=np.int64) if self.segments is None else np.asarray(self.segments)
        self.segment_of = segments
        frames, self.scorers = [], {}
        for s in np.unique(segments):
            rows = np.flatnonzero(segments == s)
            rules = mine_rules(self.train[rows], self.min_support, self.min_confidence, self.max_len)
            self.scorers[int(s)] = _RuleScorer(rules, n_items, self.metric)
            frames.append(rules.assign(segment=int(s), segment_users=len(rows)))
        self.rules = pd.concat(frames, ignore_index=True)
        if self.verbose:
            sizes = self.rules.antecedent.map(len).value_counts().sort_index().to_dict() if len(self.rules) else {}
            print(f"[assoc] {len(self.rules)} rules ({', '.join(f'{v} with {k} game(s) => 1' for k, v in sizes.items())})"
                  f" in {len(self.scorers)} segment(s), {time.time() - t0:.1f}s", flush=True)
        return self

    def score(self, users):
        users = np.asarray(users)
        out = np.empty((len(users), self.train.shape[1]))
        seg = self.segment_of[users]
        for s in np.unique(seg):
            pos = np.flatnonzero(seg == s)
            out[pos] = self.scorers[int(s)].score(self.train[users[pos]], self.agg)
        return (out + self.tiebreak).astype(np.float32)

    def top_rule(self, user: int, item: int) -> dict | None:
        """The strongest rule (by ``metric``) that recommends ``item`` to ``user``, or None."""
        scorer = self.scorers[int(self.segment_of[user])]
        if not len(scorer.rules):
            return None
        owned = set(self.train[user].indices.tolist())
        best = None
        for r in np.flatnonzero(scorer.rule_cons == item):
            ante = scorer.antecedents[scorer.rule_ante[r]]
            if set(ante) <= owned and (best is None or scorer.rule_value[r] > scorer.rule_value[best]):
                best = r
        if best is None:
            return None
        row = scorer.rules.iloc[best]
        return {"antecedent": list(row.antecedent), "consequent": int(row.consequent),
                "support": float(row.support), "confidence": float(row.confidence), "lift": float(row.lift),
                "segment": int(self.segment_of[user])}


def archetype_segments(run_dir, n_users: int, k: int = 5) -> np.ndarray:
    """Dominant archetype per user from a trained run (its saved archetypes, or K fitted on its vectors)."""
    from pathlib import Path

    run_dir = Path(run_dir)
    if (run_dir / "archetypes.npz").exists():
        weights = np.load(run_dir / "archetypes.npz")["S"]
    elif (run_dir / "embeddings.npz").exists():
        from ..archetypes.profile import fit_archetypes
        from ..config import ArchetypeConfig

        emb = np.load(run_dir / "embeddings.npz")
        items = pd.read_parquet(run_dir / "items.parquet")
        weights = fit_archetypes(emb["user_factors"], emb["item_factors"], items, ArchetypeConfig(k=k)).weights
    else:
        raise ValueError(f"{run_dir} has neither archetypes.npz nor embeddings.npz")
    if len(weights) != n_users:
        raise ValueError(f"{run_dir} has {len(weights)} users, the training data {n_users}")
    return weights.argmax(1)
