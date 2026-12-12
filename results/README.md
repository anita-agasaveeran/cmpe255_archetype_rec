# Evaluation Results

This directory contains evaluation tables, visualizations, and experimental results for ArchetypeRec.

## Results Organization

| Directory | Description |
|---|---|
| `training/` | Training loss and validation metrics |
| `model_comparison/` | Ranking metrics and confidence intervals |
| `statistical_tests/` | Statistical significance tests |
| `user_segments/` | Player segment analysis |
| `beyond_accuracy/` | Coverage, popularity bias, novelty, diversity, and personalization |
| `tuning/` | Hyperparameter tuning results |
| `ablations/` | Ablation experiment results |
| `experimental/` | Tuning and ablation visualizations |
| `archetypes/` | Archetype analysis and explained variance |
| `clustering/` | Clustering comparisons |
| `dimensionality_reduction/` | PCA, t-SNE, and UMAP |
| `tensorboard/` | TensorBoard visualization evidence |
| `failure_cases/` | Recommendation failure analysis |

## Dataset Separation

- `synthetic/`: Development and implementation testing.
- `full/`: Final Steam dataset evaluation.
- `full_cross_model/`: Full-data cross-model failure analysis.

Development tuning experiments are stored separately from full-data test results.

## Final Evaluation Summary

- 56,391 players
- 4,800 games
- Four evaluated recommendation models
- Six player archetypes
- 57 full-data graphs
- 76 experimental graphs
- Three TensorBoard screenshots

## Validation

- 48 ranking metric checks passed.
- 24 cross-model consistency checks passed.
- Full-data pipeline input validation passed.

## Reproduce Full-Data Results

The processed Steam dataset and saved model artifacts are required.

Run the following commands from the project root:

```bash
python scripts/import_final_evaluations.py

python scripts/generate_cross_model_results.py \
  --dataset full --run-prefix final

python scripts/generate_archetype_sweep_results.py \
  --dataset full --run-prefix final \
  --config configs/evaluation_full.yaml

python scripts/generate_embedding_results.py \
  --dataset full --run-prefix final

python scripts/generate_popularity_history_results.py

python scripts/generate_final_tuning_plots.py

python scripts/generate_final_tensorboard.py

python scripts/verify_cross_model_results.py \
  --dataset full --run-prefix final \
  --config configs/evaluation_full.yaml
```

The scripts reuse saved experimental artifacts without retraining the models.

## TensorBoard

```bash
python -m tensorboard.main \
  --logdir results/tensorboard/full \
  --host 127.0.0.1 \
  --port 6007 \
  --load_fast=false
```

Open http://127.0.0.1:6007 in a browser.

Generated event logs and embedding tensors are excluded from Git. Screenshots are committed in `tensorboard/screenshots/`.

## Additional Documentation

- `docs/part_c_evaluation.md`
- `docs/experiments_and_results.md`
- `docs/archetype_names.md`