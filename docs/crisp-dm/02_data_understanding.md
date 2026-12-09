# Phase 2 — Data Understanding

**Owner:** Part A (Salih Eren Yüzbaşıoğlu)

## 2.1 Data Sources
- **Primary dataset:** UCSD Steam Dataset (Australian users), curated by Julian McAuley's lab (`australian_users_items.json.gz` and `steam_games.json.gz`).
- Full schema, provenance, licensing, ethical notes, and known biases are documented in [docs/data_card.md](../data_card.md).

## 2.2 Executed EDA & Key Findings
All exploratory visualizations and summary tables are executed and committed in [notebooks/eda.ipynb](../../notebooks/eda.ipynb) with exported figures in `results/part_a/`:

- **Heavy-tailed playtime (`fig_distributions.png`):** A large share of owned Steam games have zero or under 30 minutes of playtime (bundles, giveaways, backlog). Filtering at $\ge 30$ minutes removes 46% of metadata-matched interactions (`4,212,862 → 2,268,483`), isolating genuine engagement.
- **Extreme sparsity & popularity long tail:** After cleaning and 5-user / 10-game $k$-core filtering, the matrix contains **56,391 users**, **4,800 games**, and **2,234,249 interactions** (**0.83% density**, 99.17% sparse). A tiny head of free-to-play and blockbuster titles accounts for a disproportionate share of ownership.
- **Metadata missingness (`fig_cleaning_funnel.png`):** `1,747` of `10,768` raw games (~16% of titles, **17% of interactions**) lack entries in `steam_games.json.gz`.
- **Anomalous accounts (`fig_outliers_pca.png`):** A small tail of accounts owns thousands of games with near-zero median playtime and high fraction under 1 hour (bundle collectors / idling bots), clearly separated along PC1–PC2 of the 6 behavioral features.

## 2.3 Data Quality Summary
| Stage | Users | Games | Interactions | Notes |
|---|---:|---:|---:|---|
| Raw Steam libraries | 70,912 | 10,978 | 5,153,209 | Deduplicated `(user_id, item_id)` |
| Bot-like outlier removal (1%) | 70,197 | 10,768 | 5,056,780 | 715 accounts flagged by IsolationForest + `max_items=5000` |
| Metadata join | 68,090 | 9,021 | 4,212,862 | 1,747 games without metadata dropped (evaluated vs. KNN imputation in Phase 3) |
| Playtime $\ge 30$ min | 66,797 | 7,786 | 2,268,483 | Removes unplayed bundle backlog |
| $k$-core (5u / 10g) | **56,391** | **4,800** | **2,234,249** | Final density **0.83%** |
