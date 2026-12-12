# Phase 3 — Data Preparation

**Owner:** Part A (Salih Eren Yüzbaşıoğlu)

## 3.1 Cleaning Pipeline (`archetyperec/data/clean.py`)
1. **Deduplication:** Drop duplicate `(user_id, item_id)` rows.
2. **Unsupervised bot removal (`outliers.py` & `outlier_compare.py`):** Compute 6 behavioral features (`log_n_items`, `log_total_playtime`, `log_median_playtime`, `frac_under_1h`, `frac_recent`, `top1_share`), apply a hard cap (`max_items=5000`), and remove the top 1% anomalous accounts. We compare **IsolationForest**, **LOF**, and **ECOD** (`results/part_a/outlier_agreement.csv`, `outlier_downstream.csv`).
3. **Metadata handling (`impute.py`, `DataConfig.impute_missing_metadata`):** By default (`data.impute_missing_metadata=false`), the pipeline drops games missing from `steam_games.json.gz` so every recommendation has real titles and tags. Setting `--set data.impute_missing_metadata=true` (with `data.impute_k_neighbors=10`) retains those interactions and imputes tags/genres via **co-ownership KNN** inside `prepare()`. A controlled drop-vs-impute ablation on the 618-player benchmark (`results/part_a/drop_vs_impute_ablation.csv`) quantifies the coverage vs. explainability trade-off.
4. **Positive-interaction threshold:** Retain pairs with `playtime_forever >= 30` minutes so unplayed bundle purchases do not pollute implicit positives.
5. **Iterative $k$-core pruning:** Repeatedly filter until every user has $\ge 5$ games and every game has $\ge 10$ users, ensuring stable graph neighborhoods and reliable per-user holdout splits.

## 3.2 Split Strategy & Justification (`split.py` & `cold_start.py`)
- **Why random per-user 70/10/20 split (`split_per_user`):** `australian_users_items.json.gz` provides cumulative lifetime playtime (`playtime_forever`) and recent 2-week playtime (`playtime_2weeks`), but **no purchase or first-play timestamps**. A global chronological split is therefore impossible. Splitting 70% train / 10% validation / 20% test *per user* (with a fixed seed and at least 1 training item per user) evaluates every user fairly without leaking test edges into training or graph normalization.
- **Cold-start whole-user split (`split_cold_start_users`):** To evaluate the web app's "build my library" feature for visitors not present in training, we hold out 10% of **entire users** before training and split each held-out user's games 50/50 into `cold_query` (input to fold-in) and `cold_target` (ground truth). Summary saved to `results/part_a/cold_start_summary.json`.

## 3.3 Graph Augmentation & Game-Side Features
- **Graph augmentation (Part B):** Edge dropout on the bipartite interaction graph (DropEdge/SGL style) and configurable negative sampling (uniform vs. popularity-weighted) replace image-style augmentations for graph collaborative filtering.
- **Game-side TF-IDF + SVD clusters (`game_clusters.py`):** TF-IDF over game tags and genres followed by Truncated SVD and K-Means clustering (`results/part_a/tfidf_game_clusters.csv`, `fig_tfidf_clusters.png`) provides content-based game families to cross-check and name user archetypes.
