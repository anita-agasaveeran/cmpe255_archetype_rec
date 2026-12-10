# Phase 1 — Business Understanding

**Owner:** Part A (Salih Eren Yüzbaşıoğlu)

## 1.1 Problem Statement
Steam hosts tens of thousands of PC games across highly skewed popularity tiers. Standard collaborative filtering models recommend accurate titles but behave as **black boxes**: players cannot see *why* a game was recommended or steer recommendations toward a different mood (e.g., shifting from multiplayer shooters to story-rich stealth or indie roguelikes) without rebuilding their library.

**ArchetypeRec** solves this by learning latent user and game embeddings with **LightGCN** and fitting **Archetypal Analysis (AA)** on the centered user embeddings. Every player is represented as a convex combination of $K$ extreme, interpretable player archetypes—and moving those mixture weights immediately re-ranks recommendations.

## 1.2 Stakeholders
- **PC Gamers (end users):** Discover unseen games beyond top-10 bestsellers, inspect plain-language archetype explanations, and interactively remix their taste profile (including new visitors via "build my library" fold-in).
- **Storefront / Platform Curators:** Improve catalogue discovery (long-tail coverage) without sacrificing ranking accuracy.
- **Course Evaluators / Data Scientists:** Verify reproducible CRISP-DM execution, rigorous ablations, statistical testing, and cloud deployment.

## 1.3 Success Criteria
| Dimension | Target Criterion |
|---|---|
| **Ranking accuracy** | Beat Popularity, PureSVD, and Item-kNN on full-catalogue test **nDCG@20** (3-seed results: EASE `0.354`, tuned LightGCN `0.330` vs. tuned Item-kNN `0.290` and Popularity `0.250`; LightGCN is served because archetypes/remixing require user vectors) |
| **Catalogue discovery** | Achieve **Coverage@20 ≥ 40%** across the 4,800-game catalogue (achieved: `43%` with vector MMR diversity re-ranking at +0.0002 nDCG@20, vs. `1.5%` for Popularity) |
| **Explainability & steerability** | Recover distinct, tag-coherent archetypes (positive tag lifts, balanced user shares) where remixing weights visibly shifts top-10 genres |
| **Cold-start usability** | Support unseen visitors via whole-user holdout validation and real-time `POST /recommend` fold-in |
| **Operational efficiency** | CPU-only inference from frozen NumPy/Parquet artifacts with sub-10 ms ranking latency |

## 1.4 Risks & Mitigations
- **No purchase timestamps in UCSD Steam libraries:** Cannot run a strict chronological split → mitigated by seeded per-user 70/10/20 holdout plus whole-user cold-start evaluation (`archetyperec/data/cold_start.py`).
- **Bot / bundle-farmer accounts:** Unsupervised anomaly detection has no ground-truth labels → mitigated by comparing IsolationForest, LOF, and ECOD (`archetyperec/data/outlier_compare.py`) and capping extreme libraries.
- **Missing game metadata (1,747 games / 17% of interactions):** Dropping games risks losing signal → evaluated via drop-vs-KNN-imputation ablation (`archetyperec/data/impute.py`).
- **Shared base with CMPE 256:** Explicitly document shared base modules (`archetyperec/` data, LightGCN, AA solver, base API) vs. new CMPE 255 contributions (CRISP-DM, cold-start split, imputation, outlier comparison, TF-IDF clusters, edge dropout, Optuna/ablations, association rules, full visualization suite, fold-in web app, cloud pipeline).

## 1.5 Resource Inventory
- **Data:** UCSD Steam dataset (`australian_users_items.json.gz`, `steam_games.json.gz`, ~77 MB compressed).
- **Compute:** Laptop CPU (dev 5k-user sample & unit tests), Google Colab T4 / Apple Silicon GPU (full 56k-user LightGCN training, ~33 min on T4).
- **Software:** Python 3.12, PyTorch, NumPy/SciPy, scikit-learn, pandas/PyArrow, FastAPI, TensorBoard, Optuna, Docker.
