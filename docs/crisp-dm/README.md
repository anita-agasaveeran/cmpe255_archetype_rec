# CRISP-DM Methodology — ArchetypeRec (CMPE 255)

**Owner:** Salih Eren Yüzbaşıoğlu (Part A — Data and methodology)

ArchetypeRec follows the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) lifecycle from problem framing through cloud deployment and monitoring. Each phase is documented in its own file below and linked to the concrete code, notebooks, figures, and cards produced by the team.

## Phase Index & Artifacts

| Phase | Document | Key Artifacts |
|---|---|---|
| 1. Business Understanding | [01_business_understanding.md](01_business_understanding.md) | Problem framing, stakeholders, success criteria, risks, resource inventory |
| 2. Data Understanding | [02_data_understanding.md](02_data_understanding.md) | `docs/data_card.md`, executed `notebooks/eda.ipynb`, `results/part_a/fig_cleaning_funnel.png`, `fig_distributions.png` |
| 3. Data Preparation | [03_data_preparation.md](03_data_preparation.md) | `archetyperec/data/clean.py`, `split.py`, `cold_start.py`, `impute.py`, `outlier_compare.py`, `game_clusters.py`, `results/part_a/*.csv` |
| 4. Modeling | [04_modeling.md](04_modeling.md) | `archetyperec/models/` (Popularity, Item-kNN, PureSVD, LightGCN, FP-Growth), Optuna sweep, ablations, `docs/model_card.md`, `docs/design_choices.md` |
| 5. Evaluation | [05_evaluation.md](05_evaluation.md) | Per-user metrics, significance tests, beyond-accuracy plots, clustering comparison (AA vs. k-means++/GMM/Ward/HDBSCAN), `results/` |
| 6. Deployment | [06_deployment.md](06_deployment.md) | FastAPI serving (`POST /recommend` cold-start fold-in + remix), Web UI, Docker, CI/CD, cloud training pipeline, monitoring & retraining |

## Mapping CRISP-DM to KDD and SEMMA

| CRISP-DM Phase | KDD Equivalent | SEMMA Equivalent | How ArchetypeRec Implements It |
|---|---|---|---|
| 1. Business Understanding | Domain understanding & goal definition | *(Implicit prior to Sample)* | Define explainable & steerable Steam discovery; beat Item-kNN on nDCG@20 with high catalogue coverage |
| 2. Data Understanding | Selection & exploratory analysis | **S**ample, **E**xplore | Audit UCSD Steam libraries (70,912 users, 5.15M rows); log-playtime, long-tail, metadata missingness, bot PCA (`notebooks/eda.ipynb`) |
| 3. Data Preparation | Preprocessing & Transformation | **M**odify | IsolationForest/LOF/ECOD bot removal, 30-min threshold, k-core (5u/10g), per-user & cold-start splits, KNN tag imputation, edge dropout, TF-IDF game clusters |
| 4. Modeling | Data Mining | **M**odel | Train Popularity, Item-kNN, PureSVD, LightGCN (BPR), FP-Growth rules, and centered FISTA Archetypal Analysis; Optuna tuning & ablations |
| 5. Evaluation | Interpretation / Evaluation | **A**ssess | Full-catalogue Recall/nDCG/Coverage/MRR, paired bootstrap/Wilcoxon tests, segment & failure-mode analysis, AA vs. clustering metrics |
| 6. Deployment | Actionable knowledge use | *(Post-Assess operationalization)* | Freeze NumPy/Parquet run artifacts, serve FastAPI + Web UI in CPU-only Docker, run cloud pipeline + CI, monitor drift & feedback |
