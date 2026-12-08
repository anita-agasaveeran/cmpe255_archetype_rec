# Part C: Evaluation, Visualization and Archetypes

## Overview

Part C evaluates the performance, recommendation quality, and interpretability of ArchetypeRec. The evaluation follows the Evaluation phase of the CRISP-DM methodology.

## Evaluation Objectives

- Compare recommender models using consistent evaluation metrics.
- Measure recommendation accuracy and ranking quality.
- Assess statistical significance between models.
- Analyze recommendation performance across player groups.
- Evaluate recommendation diversity, novelty, and personalization.
- Interpret player archetypes and identify model limitations.

## Evaluation Metrics

The recommender models are evaluated at K = 10, 20, and 50 using:

- Recall
- Precision
- Hit Rate
- Normalized Discounted Cumulative Gain (nDCG)
- Catalog Coverage

Bootstrap confidence intervals and paired Wilcoxon tests are used to assess the reliability of model comparisons.

## Beyond-Accuracy Evaluation

Additional evaluation metrics include:

- Popularity bias
- Long-tail recommendation share
- Novelty
- Intra-list diversity
- Personalization

## Player Segmentation

Players are analyzed according to their library size, preference for popular or niche games, and dominant archetype.

## Archetype and Clustering Analysis

Archetypal analysis is compared with:

- K-means++
- Gaussian Mixture Models
- Ward hierarchical clustering
- HDBSCAN

Clustering performance is evaluated using the Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score.

PCA, t-SNE, and UMAP are used to examine the structure of player embeddings.

## Failure Analysis

Failure analysis identifies players with zero successful recommendations, performance differences between player groups, and light players receiving only popular games.

## Reproducibility

The synthetic evaluation pipeline can be executed from the project root:

```bash
python scripts/generate_part_c_results.py --dataset synthetic
```

The generated figures and evaluation tables are stored in the `results/` directory.

## Current Validation Status

The synthetic evaluation pipeline has successfully completed six core stages, producing 63 PNG visualizations and 37 CSV files.
The last verified regression test run passed 548 automated tests. All 48 ranking metric verification checks and 24 cross-model consistency checks passed.
Real-data evaluation, tuning and ablation results, and final archetype interpretations require the corresponding experimental artifacts from the team.
Synthetic results are used for development and verification and are not presented as final Steam dataset findings.

## Evaluation Artifacts

- `archetyperec/evaluation/`
- `archetyperec/visualization/`
- `configs/evaluation.yaml`
- `scripts/generate_part_c_results.py`
- `docs/experiments_and_results.md`
- `docs/archetype_names.md`
- `results/`