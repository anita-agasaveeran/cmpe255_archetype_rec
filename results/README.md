# Evaluation Results

This directory contains the evaluation tables, model-metric visualizations, and experimental analysis generated for ArchetypeRec.

## Results Organization

| Directory | Description |
|---|---|
| `training/` | Training loss and validation metrics |
| `model_comparison/` | Model performance and confidence intervals |
| `statistical_tests/` | Statistical significance results |
| `user_segments/` | Player segment analysis |
| `beyond_accuracy/` | Coverage, popularity bias, novelty, diversity, and personalization |
| `tuning/` | Hyperparameter tuning visualizations |
| `ablations/` | Ablation experiment results |
| `archetypes/` | Archetype weights, variance, and tag analysis |
| `clustering/` | Player-type clustering comparisons |
| `dimensionality_reduction/` | PCA, t-SNE, and UMAP visualizations |
| `tensorboard/` | Game embedding projector artifacts |
| `failure_cases/` | Recommendation failure analysis |

## Dataset Separation

Results are organized by dataset to distinguish synthetic development experiments from real Steam dataset experiments.
Synthetic results are intended for implementation testing and reproducibility verification.
Real-data results must be generated from the corresponding trained models, processed datasets, and verified evaluation splits.

## Generate Synthetic Results

Run the following command from the project root:

```bash
python scripts/generate_part_c_results.py --dataset synthetic
```

## Validation Summary

The verified synthetic pipeline produced:

- 63 PNG visualizations
- 37 CSV result files
- 48 successful ranking metric verification checks
- 24 successful cross-model consistency checks
- Six completed core evaluation stages

## Experimental Results

Final tuning, ablation, and real-data results depend on the availability of the corresponding experimental artifacts.

See `docs/experiments_and_results.md` for the evaluation methodology and discussion.