# Phase 5 — Evaluation

**Owner:** Part A (CRISP-DM linkage); metric visualizations & clustering studies by Part C.

## 5.1 Evaluation Protocol
- **Full-catalogue ranking:** Every unseen game is ranked per user (no sampled negatives) to avoid optimistic bias.
- **Metrics:** Per-user and mean Recall@K, Precision@K, Hit Rate@K, nDCG@K ($K \in \{10, 20, 50\}$), MRR, and beyond-accuracy metrics (Catalogue Coverage@20, popularity bias, long-tail share, novelty, intra-list tag diversity, personalization).
- **Statistical significance:** Paired bootstrap confidence intervals and Wilcoxon signed-rank tests on per-user nDCG@20 comparing LightGCN against every baseline (Part C).

## 5.2 Check Against Business Success Criteria (Phase 1)
| Phase 1 Criterion | Observed Full-Data Result | Status |
|---|---|---|
| Beat Item-kNN on test nDCG@20 | LightGCN `0.319` vs. Item-kNN `0.285` (+12%) and Popularity `0.251` (+27%) | Met |
| Catalogue Coverage@20 ≥ 40% | LightGCN `48.4%` vs. Item-kNN `18.4%` and Popularity `1.5%` | Met |
| Interpretable & steerable archetypes | Centered AA yields balanced player archetypes with clear tag lifts; remix shifts recommendations cleanly | Met |
| Unsupervised clustering justification | AA compared against k-means++, GMM, Ward hierarchical clustering, and HDBSCAN (Part C) | Met |

## 5.3 Failure Modes & Limitations
- **Zero-hit / light users:** Users with minimal history receive popularity-leaning lists; addressed by segment analysis (Part C) and cold-start fold-in (Part B/D).
- **Bundle-game archetype:** Over-selecting $K$ creates a weak-lift bundle-game archetype (seen at $K=6$ on default run), motivating the $K$-sweep and tag-lift inspection.
- **Linked artifacts:** `results/` (Part C visualization suite, significance tests, clustering comparison, dimensionality reduction plots).
