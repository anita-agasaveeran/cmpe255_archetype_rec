"""Unit and integration tests for CMPE 255 Part A (Data and methodology).

Owner: Part A (Salih Eren Yuzbasioglu).
"""
from __future__ import annotations

import numpy as np

from archetyperec.data.cold_start import cold_start_summary, split_cold_start_users
from archetyperec.data.game_clusters import cluster_games_tfidf
from archetyperec.data.impute import impute_missing_metadata, run_drop_vs_impute_ablation
from archetyperec.data.outlier_compare import compare_outlier_detectors, ecod_scores
from archetyperec.data.synthetic import make_synthetic


def test_cold_start_split_disjoint_users_and_nonempty_query_target():
    raw, _, _ = make_synthetic(n_users=80, n_items=40, n_archetypes=3, n_bots=2, seed=7)
    pos = raw[raw["playtime_forever"] >= 30].drop_duplicates(["user_id", "item_id"])
    df = split_cold_start_users(pos, cold_user_frac=0.15, query_frac=0.5, seed=7)

    warm_u = set(df.loc[df["split"].isin(["train", "val", "test"]), "user_id"])
    cold_u = set(df.loc[df["split"].isin(["cold_query", "cold_target"]), "user_id"])
    assert warm_u and cold_u
    assert warm_u.isdisjoint(cold_u)

    # Every cold user with >=2 items has both query and target items.
    for uid, grp in df[df["user_id"].isin(cold_u)].groupby("user_id"):
        splits = set(grp["split"])
        assert "cold_query" in splits
        if len(grp) >= 2:
            assert "cold_target" in splits

    summary = cold_start_summary(df)
    assert summary["warm_users"] == len(warm_u)
    assert summary["cold_users"] == len(cold_u)


def test_metadata_imputation_and_ablation():
    raw, items, _ = make_synthetic(n_users=120, n_items=50, n_archetypes=3, n_bots=2, seed=11)
    pos = raw[raw["playtime_forever"] >= 30].drop_duplicates(["user_id", "item_id"])

    # Drop 20% of items from metadata table.
    partial_items = items.iloc[:40].copy()
    expanded, stats = impute_missing_metadata(pos, partial_items, k_neighbors=5)
    assert stats["missing_items_total"] > 0
    assert stats["imputed_via_knn"] + stats["imputed_via_fallback"] == stats["missing_items_total"]
    assert expanded["metadata_imputed"].sum() == stats["missing_items_total"]

    ablation = run_drop_vs_impute_ablation(pos, partial_items, min_user_items=3, min_item_users=3, seed=11)
    assert set(ablation["strategy"]) == {"drop_missing_metadata", "knn_impute_metadata"}
    assert int(ablation.loc[ablation["strategy"] == "knn_impute_metadata", "interactions"].iloc[0]) >= int(
        ablation.loc[ablation["strategy"] == "drop_missing_metadata", "interactions"].iloc[0]
    )


def test_outlier_comparison_iforest_lof_ecod():
    raw, items, _ = make_synthetic(n_users=120, n_items=50, n_archetypes=3, n_bots=6, seed=13)
    scores_df, agree_df, downstream_df = compare_outlier_detectors(
        raw, items, contamination=0.05, min_playtime_minutes=30, min_user_items=3, min_item_users=3, seed=13
    )
    assert {"score_iforest", "score_lof", "score_ecod"} <= set(scores_df.columns)
    assert len(agree_df) == 3  # 3 pairs among 3 detectors
    assert {"none", "iforest", "lof", "ecod"} <= set(downstream_df["detector"])

    # ECOD gives higher scores to extreme outliers than to typical points.
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(100, 4))
    X[0] = 20.0
    sc = ecod_scores(X)
    assert int(np.argmax(sc)) == 0


def test_game_tfidf_svd_clustering():
    _, items, _ = make_synthetic(n_users=60, n_items=60, n_archetypes=4, n_bots=0, seed=17)
    clustered, summary, diag = cluster_games_tfidf(items, n_clusters=5, svd_dim=8, seed=17)
    assert len(clustered) == len(items)
    assert len(summary) == 5
    assert diag["n_clusters"] == 5
    assert 0.0 < diag["svd_explained_variance"] <= 1.0
