# Part C: Evaluation, Visualization and Archetypes

## Overview

Part C evaluates the performance, recommendation quality, and interpretability of ArchetypeRec using the Evaluation phase of CRISP-DM.

## Dataset

- Players: 56,391
- Games: 4,800
- Processed interactions: 2,234,249
- LightGCN embedding dimensions: 128
- Final archetypes: 6

## Model Evaluation

Four recommendation models were evaluated:

- Popularity
- Item-kNN
- PureSVD
- LightGCN

Evaluation was conducted at K = 10, 20, and 50 using recall, precision, hit rate, nDCG, and catalog coverage.
LightGCN achieved the highest ranking scores at all three recommendation list sizes.

## Statistical Analysis

- 95% bootstrap confidence intervals
- 2,000 bootstrap samples
- Paired Wilcoxon tests
- Holm correction for multiple comparisons

All 36 statistical comparisons favored LightGCN with statistically significant improvements.

## Additional Evaluation

- Player activity and preference segments
- Catalog coverage and popularity bias
- Popularity compared with player history
- Long-tail recommendations
- Novelty, diversity, and personalization
- Recommendation failure rates

## Archetype Analysis

Eight configurations were evaluated using 3 to 10 archetypes.
Six archetypes were selected because they provided balanced player groups and interpretable gaming preferences.
Archetypal analysis was compared with K-means++, Gaussian Mixture Models, Ward clustering, and HDBSCAN.
PCA, t-SNE, and UMAP were used to visualize player embeddings.

## TensorBoard

TensorBoard includes:

- Test metrics for all four models
- Final LightGCN hyperparameters
- Interactive visualization of 4,800 game embeddings
- Game titles and archetype metadata

Screenshots are available in `results/tensorboard/screenshots/`.

## Reproducibility

Run commands from the project root.
The full-data evaluation requires the processed Steam dataset and saved model artifacts provided by Part B.
Import and verify saved model evaluations:

```bash
python scripts/import_final_evaluations.py
```

Validate the full-data pipeline:

```bash
python scripts/generate_part_c_results.py \
  --dataset full \
  --run-prefix final \
  --config configs/evaluation_full.yaml \
  --skip-model-evaluation \
  --skip-archetype-sweep \
  --validate-only
```

Verify the generated results:

```bash
python scripts/verify_cross_model_results.py \
  --dataset full \
  --run-prefix final \
  --config configs/evaluation_full.yaml
```

## Validation Status

- 48 ranking metric checks passed.
- 24 cross-model consistency checks passed.
- 598 automated tests passed before the final supplementary changes.
- 57 full-data graphs generated.
- 76 experimental graphs generated.
- Three TensorBoard screenshots saved.
- Full-data pipeline input validation passed.

The individual analysis scripts were executed successfully. Complete end-to-end execution of the updated full-data pipeline has not been retested.
Synthetic results are retained separately for development and testing.

## Evaluation Artifacts

- `archetyperec/evaluation/`
- `archetyperec/visualization/`
- `configs/evaluation_full.yaml`
- `scripts/`
- `docs/experiments_and_results.md`
- `docs/archetype_names.md`
- `results/`