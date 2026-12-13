# CMPE 255 Report Sections — Part A (Abstract, Introduction, Related Work & Data)

**Owner:** Salih Eren Yüzbaşıoğlu (Part A — Data and methodology)

---

## Abstract

Digital game storefronts such as Steam host tens of thousands of titles with heavily skewed popularity distributions, leaving players dependent on black-box collaborative filtering systems that neither explain why a game is recommended nor allow users to steer recommendations interactively. We present **ArchetypeRec**, an end-to-end, CRISP-DM-guided recommender system built on the UCSD Steam dataset (70,912 raw libraries; 56,391 users, 4,800 games, and 2,234,249 positive interactions after cleaning). Our pipeline benchmarks Popularity, PureSVD, Item-kNN, FP-Growth association rules, **EASE** (closed-form item-item collaborative filtering), and **LightGCN** (graph convolutional collaborative filtering with BPR loss), paired with **centered Archetypal Analysis (AA)** solved via alternating FISTA. On full-catalogue ranking (3 seeds), EASE achieves the highest overall accuracy (**0.354** nDCG@20), ahead of tuned LightGCN (**0.330**), tuned Item-kNN (**0.290**), and Popularity (**0.250**). However, we serve **LightGCN** because archetypes, interactive remixing, per-item archetype explanations, and new-visitor fold-in all require user embeddings—at a transparent **0.024 nDCG@20** trade-off—and on our whole-user cold-start split with 3 games given, LightGCN fold-in outperforms EASE (**0.384** vs. **0.311** nDCG@20). Adding vector-based MMR diversity re-ranking further lifts test coverage@20 from **36% to 43%** with negligible accuracy change (+0.0002). For CMPE 255, we extend the shared base with full CRISP-DM documentation, executed EDA, cold-start splitting, co-ownership KNN metadata imputation, outlier-detector comparison (IsolationForest, LOF, ECOD), TF-IDF game clustering, edge-dropout augmentation, Optuna tuning, ablations, comprehensive visualizations, and a deployed web app.

*(Word count: ~238 words — within the 300-word limit.)*

---

## 1. Introduction

Modern PC gaming platforms such as Steam offer catalogues exceeding tens of thousands of titles spanning dozens of genres and micro-tags. Because user ownership is extraordinarily sparse (below 1% density after filtering) and dominated by a narrow head of free-to-play and blockbuster releases, effective recommendation is essential for both player discovery and long-tail catalogue exposure.

High-performing neural and graph-based collaborative filtering models—such as LightGCN—capture multi-hop user-item co-ownership structure well, yet suffer from two practical shortcomings:
1. **Opacity:** Recommendations are produced by inner products in an unlabelled latent space, giving players no intuitive explanation for *why* a title appears.
2. **Lack of user control:** Standard recommenders offer no lightweight way for a player to steer recommendations toward a different mood (e.g., shifting from competitive shooters toward story-rich RPGs or indie roguelikes) or for a first-time visitor with no account history to obtain personalized results.

**ArchetypeRec** addresses both gaps within a rigorous **CRISP-DM** data-mining methodology (`docs/crisp-dm/`):
- **Accurate graph representation:** LightGCN learns 64-dimensional user and game embeddings on the cleaned Steam interaction graph using BPR loss.
- **Interpretable, steerable player archetypes:** Centered Archetypal Analysis represents each player as a convex combination of $K$ extreme "pure" player types on the convex hull of the embedding cloud, each readable via its top games and over-represented tag lifts. Adjusting a player's archetype weights shifts their embedding linearly and re-ranks recommendations in milliseconds.
- **End-to-end engineering & data rigor:** We document every CRISP-DM phase (and map CRISP-DM onto KDD and SEMMA), evaluate unsupervised bot detectors (IsolationForest, LOF, ECOD), test co-ownership KNN metadata imputation against dropping incomplete games, introduce a whole-user cold-start split for unseen-visitor fold-in, and deploy CPU-only inference backed by frozen NumPy artifacts.

*Shared-base disclosure:* The core data-cleaning script, LightGCN trainer, alternating FISTA AA solver (adapted from the team's CMPE 255 archetypal-analysis short-story repository), and base FastAPI routes form a shared base (`archetype_rec`, tag `base-v1`) also used in CMPE 256. All CRISP-DM documentation, EDA notebook, cold-start splitting, metadata imputation ablation, outlier-detector comparison, TF-IDF game clustering, graph augmentation, Optuna/ablation sweeps, FP-Growth rules, visualization suite, fold-in web app, and cloud pipeline are new CMPE 255 work.

---

## 2. Related Work

- **Implicit-feedback ranking & BPR:** Rendle et al. (UAI 2009) introduced Bayesian Personalized Ranking (BPR), optimizing pairwise ranking loss so observed user interactions score above unobserved items—well suited to Steam ownership libraries where explicit star ratings are absent.
- **Matrix factorization, PureSVD & EASE:** Cremonesi et al. (RecSys 2010) showed that truncated SVD on the binary interaction matrix (PureSVD) provides a fast linear top-$N$ baseline, while Steck (WWW 2019) introduced **EASE** (Embarrassingly Shallow Autoencoders), a closed-form L2-regularized item-item linear model with a zero-diagonal constraint that often matches or surpasses deep collaborative filters in accuracy—as confirmed on our Steam dataset (0.354 vs. 0.330 nDCG@20)—though it produces no user embeddings for archetype-based explanation or remixing.
- **Graph collaborative filtering (NGCF & LightGCN):** Wang et al. (SIGIR 2019) introduced Neural Graph Collaborative Filtering (NGCF) to propagate embeddings over the user-item bipartite graph. He et al. (SIGIR 2020) subsequently demonstrated with **LightGCN** that removing feature transformation matrices and nonlinear activations—retaining only symmetrically normalized neighborhood aggregation ($D^{-1/2} A D^{-1/2}$)—both simplifies training and consistently improves ranking accuracy.
- **Archetypal Analysis (AA):** Introduced by Cutler and Breiman (Technometrics 1994), AA approximates data points as convex combinations of extreme archetypes that are themselves convex combinations of observed points. Mørup and Hansen (Neurocomputing 2012) introduced scalable alternating projected-gradient updates and FurthestSum initialization, which our FISTA-based solver builds upon. Unlike $k$-means centroids (which average toward the interior), archetypes sit on the boundary of the data cloud and yield sharper, more human-readable profiles.
- **Explainable & steerable recommendation:** Post-hoc and intrinsic explanation methods (Zhang & Chen, FnTIR 2020) highlight that transparent user profiles improve trust and user satisfaction, especially when users can inspect and adjust profile weights directly.
- **UCSD Steam benchmark:** Our dataset originates from Julian McAuley's UCSD Steam corpus, studied in Pathak et al. (SIGIR 2017, bundle recommendation), Wan & McAuley (RecSys 2018, monotonic behavior chains), and Kang & McAuley (ICDM 2018, sequential recommendation).

---

## 3. Data

### 3.1 Dataset & Provenance
We use the **UCSD Steam (Australian users)** dataset (`australian_users_items.json.gz` and `steam_games.json.gz`, ~77 MB compressed; full provenance, schema, and bias analysis in `docs/data_card.md`). Raw libraries contain **70,912 users**, **10,978 games**, and **5,153,209 (user, game) ownership records** with cumulative (`playtime_forever`) and recent (`playtime_2weeks`) minutes played, paired with game metadata (title, genres, tags, developer, price, release date).

### 3.2 Exploratory Data Analysis & Cleaning Funnel
Our executed EDA notebook (`notebooks/eda.ipynb`, exported figures in `results/part_a/`) identifies four structural properties that drive our CRISP-DM Phase 3 preparation steps:

1. **Heavy-tailed playtime (`results/part_a/fig_distributions.png`):** Nearly half of owned Steam titles have under 30 minutes played (sale backlogs and bundles). Requiring `playtime_forever >= 30` minutes removes 46% of metadata-matched rows (`4,212,862 → 2,268,483`), filtering passive ownership from active play.
2. **Sparsity & popularity long tail:** After iterative $k$-core pruning ($\ge 5$ games per user, $\ge 10$ users per game), the cleaned graph retains **56,391 users**, **4,800 games**, and **2,234,249 interactions** (**0.83% density**, 99.17% sparse; `results/part_a/fig_cleaning_funnel.png`).
3. **Missing metadata (1,747 games / 17% of interactions):** `1,747` raw titles lack entries in `steam_games.json.gz`.
4. **Anomalous / bot-like accounts (`results/part_a/fig_outliers_pca.png`):** Extreme accounts own thousands of games with near-zero median playtime, forming a clear outlier cluster in PCA space of the 6 behavioral features.

### 3.3 Split Justification & Cold-Start Holdout
Because `australian_users_items.json.gz` contains **no purchase or first-play timestamps**, a chronological split is not possible. For warm-user evaluation, we use a seeded **per-user 70/10/20 random holdout** (`1,611,806` train / `197,306` val / `425,137` test, $\ge 1$ train item per user) so test edges never leak into graph propagation. To evaluate unseen visitors ("build my library" fold-in), we add a **whole-user cold-start split** (`archetyperec/data/cold_start.py`) holding out 10% of entire users and partitioning each cold user's history 50/50 into `cold_query` and `cold_target` (`results/part_a/cold_start_summary.json`: 556 warm vs. 62 disjoint cold users on the benchmark).

### 3.4 Data-Preparation Studies (Part A)
*Evaluation scope:* Whereas the cleaning funnel in §3.2 reports the **full 70,912-user UCSD Steam dataset**, the three controlled data-preparation comparisons below (outlier detectors, drop-vs-impute, and TF-IDF game clustering) were executed on a **618-player synthetic/sample benchmark** (`results/part_a/`) to isolate each preprocessing decision cleanly and reproducibly.

- **Outlier-Detector Comparison (`archetyperec/data/outlier_compare.py`):** Comparing **IsolationForest**, **LOF**, and **ECOD** at 3% contamination on the 6 behavioral features (`results/part_a/outlier_agreement.csv`, `outlier_downstream.csv`):
  - **IsolationForest vs. ECOD** achieve **1.000 Jaccard agreement** (Spearman $r = 0.917$), and both raise downstream Item-kNN nDCG@20 from `0.4316` (no filtering) to **`0.4480`** (+3.8%).
  - **LOF** agrees less strongly (Jaccard `0.8095`, $r = 0.7865$) and slightly reduces nDCG@20 (`0.4211`), confirming IsolationForest as a well-founded default.
- **Drop vs. Co-Ownership KNN Metadata Imputation (`archetyperec/data/impute.py`):** Simulating the 17% missing-metadata rate (`results/part_a/drop_vs_impute_ablation.csv`), KNN imputation from co-owned neighbors recovers 100% of missing-metadata games (retaining **+19.5% more interactions**, `15,260 vs. 12,774`), whereas dropping missing-metadata games achieves higher ranking precision (`Item-kNN nDCG@20 0.4600 vs. 0.4316`) and guarantees genuine titles/tags for every explanation. Both strategies are selectable in `archetyperec/config.py` and `prepare()` via `--set data.impute_missing_metadata=true` (default `false`, with `data.impute_k_neighbors=10`).
- **Game-Side TF-IDF + Truncated SVD Clustering (`archetyperec/data/game_clusters.py`):** Clustering game tag/genre TF-IDF vectors via Truncated SVD + K-Means (`k = 6`) achieves a **silhouette score of `0.6808`** (`results/part_a/tfidf_game_clusters.csv`, `fig_tfidf_clusters.png`), providing clean content-based game families to cross-check user archetypes.

---

## Video Segment Script (Part A — Problem, CRISP-DM & Data, ~1:45)

1. **Problem & Key Trade-Off (0:00–0:35):** Steam has tens of thousands of games and extreme popularity skew; standard collaborative filters act as black boxes. ArchetypeRec pairs tuned LightGCN (0.330 nDCG@20) with centered Archetypal Analysis so every player sees *why* games are recommended and can remix their taste profile live. While closed-form EASE is slightly more accurate overall (0.354 nDCG@20), we serve LightGCN because archetypes, live remixing, and cold-start fold-in all require user vectors—and for new visitors listing 3 games, LightGCN fold-in beats EASE (0.384 vs. 0.311).
2. **CRISP-DM Methodology (0:35–1:05):** Walk through the 6 CRISP-DM phases in `docs/crisp-dm/` (Business Understanding → Deployment) and our CRISP-DM ↔ KDD ↔ SEMMA mapping table.
3. **Data Understanding & Preparation (1:05–1:45):** Show `fig_cleaning_funnel.png` (70,912 → 56,391 users, 0.83% density), `fig_distributions.png` (30-min playtime cutoff & long tail), `fig_outliers_pca.png` (IsolationForest vs. LOF vs. ECOD — IF & ECOD agree 100% and lift nDCG@20 by +3.8%), our whole-user cold-start split (integrated directly into the pipeline in PR #12), our drop-vs-KNN-imputation ablation, and TF-IDF game clustering (silhouette 0.681).
