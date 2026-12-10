# Phase 4 — Modeling

**Owner:** Part A (CRISP-DM linkage); implementation & experiments by Part B.

## 4.1 Candidate Model Families
1. **Popularity (`archetyperec/models/baselines.py`):** Global ownership-count baseline; sets the floor every personalized model must beat.
2. **Item-kNN (`baselines.py`):** Cosine similarity over co-ownership vectors (top-100 neighbors per game); strong non-neural neighborhood baseline.
3. **PureSVD (`baselines.py`):** Truncated SVD of the binary user × item matrix (low rank, 8 factors optimal on popularity-heavy Steam data).
4. **EASE (`baselines.py`, PR #14):** Closed-form L2-regularized item-item autoencoder (Steck, 2019); achieves the highest overall test nDCG@20 (`0.354`) in ~1 second on CPU, but produces no user embeddings for archetypes or remixing.
5. **LightGCN (`lightgcn.py`):** Multi-layer graph convolution with symmetric $D^{-1/2} A D^{-1/2}$ normalization, no nonlinear activations or feature transformations, BPR pairwise ranking loss, L2 regularization, Adam optimizer, and early stopping on validation nDCG@20 (tuned `0.330`; served model).
6. **Association Rules / FP-Growth (`models/assoc.py`, Part B):** Global and per-archetype frequent pattern mining ("players who own A and B also play C").
7. **Archetypal Analysis (`archetypes/aa.py`, `profile.py`) & MMR Re-Ranking (`models/rerank.py`, PR #16):** Centered alternating FISTA solver with FurthestSum initialization on LightGCN user embeddings to extract $K$ extreme player archetypes, per-item archetype explanations (PR #15), and optional vector/tag MMR diversity re-ranking.

## 4.2 Tuning, Ablations & Design Choices
- **Hyperparameter tuning:** Optuna sweep on `configs/dev.yaml` over embedding `dim`, `layers`, `lr`, `reg`, and `batch_size`, logged to TensorBoard HParams (Part B, `archetyperec/tune.py`).
- **Systematic ablations:** Graph depth (`layers=0..4`), outlier removal on/off, playtime thresholds (0 / 30 / 120 min), $k$-core thresholds, edge-dropout augmentation, negative sampling, archetype centering on/off, drop-vs-impute metadata (Part A), and archetype count $K \in \{4..8\}$.
- **Linked Part B artifacts:** `docs/model_card.md`, `docs/design_choices.md`, `docs/report/methods.md`, `docs/report/experiments_part_b.md`.
