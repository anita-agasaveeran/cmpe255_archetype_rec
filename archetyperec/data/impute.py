"""Missing-metadata tag/genre imputation via co-ownership KNN + drop-vs-impute ablation.

Owner: Part A (Salih Eren Yuzbasioglu — Data and methodology).

In the base pipeline, games without metadata (1,747 games / 17% of Steam interactions) are
dropped so every recommendation can be explained. Here we implement co-ownership KNN
imputation: for each game missing metadata, we find the K most co-owned metadata-rich games
(cosine similarity on the binary item x user matrix) and impute the most frequent tags and
genres among those neighbours.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..eval.metrics import evaluate
from ..models.baselines import ItemKNN, PureSVD
from .clean import k_core
from .dataset import InteractionData
from .split import split_per_user


def impute_missing_metadata(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    k_neighbors: int = 10,
    top_tags: int = 5,
    top_genres: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Return an expanded items table with imputed tags/genres for missing-metadata games."""
    all_item_ids = sorted(interactions["item_id"].astype(str).unique())
    items_copy = items.copy()
    items_copy["item_id"] = items_copy["item_id"].astype(str)
    known_ids = set(items_copy["item_id"])
    missing_ids = [iid for iid in all_item_ids if iid not in known_ids]

    if not missing_ids:
        return items_copy.assign(metadata_imputed=False), {
            "missing_items_total": 0,
            "imputed_via_knn": 0,
            "imputed_via_fallback": 0,
        }

    # Build item x user binary matrix for co-ownership cosine similarity.
    user_codes, _ = pd.factorize(interactions["user_id"].astype(str))
    item_to_idx = {iid: idx for idx, iid in enumerate(all_item_ids)}
    item_codes = interactions["item_id"].astype(str).map(item_to_idx).to_numpy()
    mat = sp.csr_matrix(
        (np.ones(len(interactions), dtype=np.float32), (item_codes, user_codes)),
        shape=(len(all_item_ids), int(user_codes.max()) + 1),
    )
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    norms = np.where(norms > 0, norms, 1.0)
    normed = sp.diags(1.0 / norms) @ mat

    known_indices = np.array([item_to_idx[iid] for iid in all_item_ids if iid in known_ids], dtype=int)
    known_mat = normed[known_indices]
    known_id_list = [all_item_ids[i] for i in known_indices]

    meta_by_id = items_copy.set_index("item_id").to_dict(orient="index")

    # Catalogue-wide fallback tags/genres for isolated items with zero co-ownership overlap.
    global_tags = Counter(
        t for tags in items_copy["tags"] if isinstance(tags, (list, np.ndarray)) for t in tags
    )
    global_genres = Counter(
        g for genres in items_copy["genres"] if isinstance(genres, (list, np.ndarray)) for g in genres
    )
    fallback_tags = [t for t, _ in global_tags.most_common(top_tags)]
    fallback_genres = [g for g, _ in global_genres.most_common(top_genres)]

    imputed_rows: list[dict] = []
    via_knn = 0
    via_fallback = 0

    for iid in missing_ids:
        vec = normed[item_to_idx[iid]]
        sims = np.asarray((known_mat @ vec.T).toarray()).ravel()
        pos = np.where(sims > 0)[0]
        if len(pos) > 0:
            order = pos[np.argsort(-sims[pos])[:k_neighbors]]
            tag_scores: Counter[str] = Counter()
            genre_scores: Counter[str] = Counter()
            for nb_pos in order:
                w = float(sims[nb_pos])
                nb_meta = meta_by_id[known_id_list[int(nb_pos)]]
                for t in nb_meta.get("tags") or []:
                    tag_scores[str(t)] += w
                for g in nb_meta.get("genres") or []:
                    genre_scores[str(g)] += w
            imp_tags = [t for t, _ in tag_scores.most_common(top_tags)] or fallback_tags
            imp_genres = [g for g, _ in genre_scores.most_common(top_genres)] or fallback_genres
            via_knn += 1
        else:
            imp_tags = list(fallback_tags)
            imp_genres = list(fallback_genres)
            via_fallback += 1

        imputed_rows.append(
            {
                "item_id": iid,
                "title": f"Game {iid} (imputed)",
                "genres": imp_genres,
                "tags": imp_tags,
                "developer": "Unknown (imputed)",
                "price": np.nan,
                "release_date": "",
                "metadata_imputed": True,
            }
        )

    base_out = items_copy.copy()
    base_out["metadata_imputed"] = False
    expanded = pd.concat([base_out, pd.DataFrame(imputed_rows)], ignore_index=True)
    return expanded, {
        "missing_items_total": len(missing_ids),
        "imputed_via_knn": via_knn,
        "imputed_via_fallback": via_fallback,
    }


def _eval_split(interactions: pd.DataFrame, items: pd.DataFrame, min_u: int, min_i: int, seed: int) -> dict:
    filtered = k_core(interactions, min_u, min_i)
    split_df = split_per_user(filtered, val_frac=0.1, test_frac=0.2, seed=seed)
    data = InteractionData.from_frame(split_df, items)
    knn = ItemKNN(neighbors=50).fit(data.train)
    svd = PureSVD(dim=8, seed=seed).fit(data.train)
    seen_eval = (data.train + data.val).tocsr()
    knn_m = evaluate(knn, data.test, seen_eval, ks=(10, 20))
    svd_m = evaluate(svd, data.test, seen_eval, ks=(10, 20))
    return {
        "users": data.n_users,
        "items": data.n_items,
        "interactions": int(len(filtered)),
        "itemknn_ndcg@20": round(float(knn_m["ndcg@20"]), 4),
        "itemknn_recall@20": round(float(knn_m["recall@20"]), 4),
        "itemknn_coverage@20": round(float(knn_m["coverage@20"]), 4),
        "svd_ndcg@20": round(float(svd_m["ndcg@20"]), 4),
    }


def run_drop_vs_impute_ablation(
    positive_interactions: pd.DataFrame,
    items: pd.DataFrame,
    min_user_items: int = 5,
    min_item_users: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare dropping missing-metadata games vs. KNN-imputing their metadata."""
    known_ids = set(items["item_id"].astype(str))
    dropped_df = positive_interactions[positive_interactions["item_id"].astype(str).isin(known_ids)]
    imputed_items, imp_stats = impute_missing_metadata(positive_interactions, items)

    rows = [
        {"strategy": "drop_missing_metadata", **_eval_split(dropped_df, items, min_user_items, min_item_users, seed)},
        {
            "strategy": "knn_impute_metadata",
            **_eval_split(positive_interactions, imputed_items, min_user_items, min_item_users, seed),
            **imp_stats,
        },
    ]
    return pd.DataFrame(rows)
