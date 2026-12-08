"""Game-side TF-IDF tag/genre features + Truncated SVD clustering (Should-do 4).

Owner: Part A (Salih Eren Yuzbasioglu — Data and methodology).

Builds a TF-IDF matrix over each game's tags and genres, reduces dimensionality with
Truncated SVD, and clusters games with K-Means to surface interpretable content families
that complement user-embedding archetypes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


def _game_document(row: pd.Series) -> str:
    tokens: list[str] = []
    for col in ("tags", "genres"):
        val = row.get(col)
        if isinstance(val, (list, tuple, np.ndarray)):
            tokens.extend(str(t).strip().replace(" ", "_") for t in val if str(t).strip())
    return " ".join(tokens)


def cluster_games_tfidf(
    items: pd.DataFrame,
    n_clusters: int = 6,
    svd_dim: int = 16,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cluster games using TF-IDF on tags/genres + Truncated SVD + K-Means.

    Returns ``(clustered_items_df, cluster_summary_df, diagnostics_dict)``.
    """
    docs = [_game_document(row) for _, row in items.iterrows()]
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    tfidf = vec.fit_transform(docs)
    vocab = np.asarray(vec.get_feature_names_out())

    max_dim = min(svd_dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    if max_dim >= 2:
        svd = TruncatedSVD(n_components=max_dim, random_state=seed)
        reduced = svd.fit_transform(tfidf)
        explained_var = float(np.sum(svd.explained_variance_ratio_))
    else:
        reduced = tfidf.toarray()
        explained_var = 1.0

    k = min(n_clusters, max(2, len(items) - 1))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(reduced)
    sil = float(silhouette_score(reduced, labels)) if len(set(labels)) > 1 else 0.0

    clustered = items.copy()
    clustered["tfidf_cluster"] = labels
    clustered["svd_x"] = reduced[:, 0]
    clustered["svd_y"] = reduced[:, 1] if reduced.shape[1] > 1 else 0.0

    summaries = []
    for c in range(k):
        mask = labels == c
        mean_tfidf = np.asarray(tfidf[mask].mean(axis=0)).ravel()
        top_idx = np.argsort(-mean_tfidf)[:5]
        top_terms = [vocab[i].replace("_", " ") for i in top_idx if mean_tfidf[i] > 0]
        sample_titles = clustered.loc[mask, "title"].astype(str).head(4).tolist()
        summaries.append(
            {
                "cluster": int(c),
                "n_games": int(np.sum(mask)),
                "top_terms": ", ".join(top_terms),
                "sample_games": "; ".join(sample_titles),
            }
        )

    return (
        clustered,
        pd.DataFrame(summaries),
        {
            "n_games": len(items),
            "vocab_size": len(vocab),
            "svd_dim": int(reduced.shape[1]),
            "svd_explained_variance": round(explained_var, 4),
            "n_clusters": int(k),
            "silhouette": round(sil, 4),
        },
    )
