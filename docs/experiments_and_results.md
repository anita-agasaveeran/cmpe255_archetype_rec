# ArchetypeRec – Experiments and Results

**Component:** Part C – Evaluation, Visualization, and Archetype Analysis

## 1. Experimental Overview

The evaluation measures recommendation accuracy, player preferences, recommendation diversity, and model limitations using the processed Steam dataset.
Synthetic experiments were used for initial development and testing. The following results are based on the final Steam dataset unless otherwise stated.

## 2. Experimental Setup

| Parameter | Value |
|---|---:|
| Players | 56,391 |
| Games | 4,800 |
| Interactions | 2,234,249 |
| Embedding dimensions | 128 |
| Archetypes | 6 |
| Evaluation K values | 10, 20, 50 |
| Primary metric | nDCG@20 |
| Model and split seed | 0 |

## 3. Training Performance

LightGCN was trained using the following final settings:

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Layers | 2 |
| Learning rate | 0.0079 |
| Regularization | 0.0036 |
| Batch size | 4096 |
| Edge dropout | 0.15 |
| Maximum epochs | 120 |
| Early stopping patience | 3 |

Training loss, validation recall, validation nDCG, and early stopping visualizations are available in `results/training/full/`.


## 4. Model Comparison

### Results at K = 20

| Model | Recall | Precision | Hit Rate | nDCG |
|---|---:|---:|---:|---:|
| Popularity | 0.3012 | 0.0844 | 0.7624 | 0.2500 |
| Item-kNN | 0.3473 | 0.0995 | 0.8101 | 0.2891 |
| PureSVD | 0.3341 | 0.0969 | 0.7939 | 0.2753 |
| LightGCN | 0.3964 | 0.1181 | 0.8460 | 0.3295 |
| EASE | 0.4224 | 0.1270 | 0.8622 | 0.3536 |

The original four-model results use seed 0, while the EASE results are averaged across three seeds from `results/ablations/final/summary.csv`.

LightGCN achieved the highest ranking scores at K = 10, 20, and 50 among the original four models.
At K = 20, LightGCN improved nDCG by approximately 31.84% over Popularity, 13.98% over Item-kNN, and 19.71% over PureSVD.

EASE achieved the highest reported recommendation accuracy, with an nDCG@20 of approximately 0.354 compared to 0.330 for LightGCN.
LightGCN was selected for the web application because its embeddings support archetype analysis and explain player preferences, rather than because it achieved the highest accuracy.

The following figure shows the original four-model comparison.

![Model comparison](../results/model_comparison/full/ndcg_confidence_intervals.png)

## 5. Statistical Significance

Model comparisons used 95% bootstrap confidence intervals with 2,000 bootstrap samples.
Paired Wilcoxon tests with Holm correction were used to compare LightGCN against the three baseline models.
All 36 statistical comparisons were significant at the 0.05 significance level and favored LightGCN.
Results are available in `results/statistical_tests/full/`.

## 6. Player Segment Analysis

Players were grouped by activity level, popularity preference, and dominant archetype.

### Activity Groups

| Segment | Players |
|---|---:|
| Light | 16,669 |
| Moderate | 25,338 |
| Heavy | 14,384 |
| Total | 56,391 |

### Popularity Preference Groups

| Segment | Players |
|---|---:|
| Niche | 14,098 |
| Mixed | 28,195 |
| Mainstream | 14,098 |

Segment-level performance tables and visualizations are available in `results/user_segments/full/`.

## 7. Beyond-Accuracy Evaluation

### Results at K = 20

| Model | Coverage | Novelty | Diversity | Personalization |
|---|---:|---:|---:|---:|
| Popularity | 1.46% | 7.2143 | 0.6068 | 0.4766 |
| Item-kNN | 18.48% | 7.4347 | 0.6125 | 0.6697 |
| PureSVD | 3.06% | 7.5698 | 0.6001 | 0.7877 |
| LightGCN | 36.23% | 8.0082 | 0.6068 | 0.8752 |

Among the original four evaluated models, LightGCN achieved the highest catalog coverage, novelty, and personalization. Item-kNN achieved the highest intra-list diversity.

### Popularity Compared with Player History

| Model | K = 10 | K = 20 | K = 50 |
|---|---:|---:|---:|
| Popularity | +120.56% | +71.85% | +20.14% |
| Item-kNN | +102.63% | +58.87% | +12.52% |
| PureSVD | +78.61% | +42.06% | +1.23% |
| LightGCN | +60.66% | +25.97% | -11.76% |

LightGCN had the lowest average recommendation popularity relative to player history at all three list sizes.
At K = 50, LightGCN recommended games that were less popular on average than games in players' training histories.

![Popularity comparison](../results/beyond_accuracy/full/popularity_history_comparison.png)

### Additional MMR Experiment

An additional experiment conducted by Part B evaluated MMR diversity re-ranking.
Vector-based MMR at 0.3 increased coverage@20 from 36.23% to 43.23%, while nDCG@20 remained nearly unchanged.
The share of recommendations from the 100 most popular games decreased from 82.11% to 78.86%.
This experiment is separate from the original four-model evaluation.

## 8. Hyperparameter Tuning and Ablation Studies

Saved tuning and ablation results from Part B were used to generate experimental visualizations.
The LightGCN development tuning study included 21 completed Optuna trials. Trial 20 achieved the highest validation nDCG@20 of 0.238090.

Generated visualizations include:

- Tuning history
- Parameter importance
- Individual hyperparameter comparisons
- Dimension and regularization heatmap
- Parallel coordinates
- Ablation comparisons
- Preprocessing comparisons

Development tuning results are separate from full-data test results.

![Tuning heatmap](../results/experimental/final/tuning/tuning_dim_reg_heatmap.png)

Results are available in `results/experimental/`.

## 9. Archetype Analysis

### 9.1 Player Archetypes

| Archetype | Name | Players | Share |
|---|---|---:|---:|
| 1 | Indie & Platformer | 9,602 | 17.03% |
| 2 | Online Multiplayer | 9,350 | 16.58% |
| 3 | Casual & Adventure | 11,158 | 19.79% |
| 4 | Action & Story | 12,176 | 21.59% |
| 5 | Simulation & Sandbox | 8,516 | 15.10% |
| 6 | Strategy & RPG | 5,589 | 9.91% |

The names were selected using representative games and game tags.

### 9.2 Archetype Count and Explained Variance

| Archetypes | Explained Variance |
|---:|---:|
| 3 | 10.10% |
| 4 | 13.15% |
| 5 | 14.25% |
| 6 | 22.36% |
| 7 | 17.05% |
| 8 | 20.12% |
| 9 | 22.76% |
| 10 | 25.19% |

### 9.3 Archetype Selection

Six archetypes were selected because they provided the most balanced player groups among the tested configurations.
The smallest group contained 9.91% of players, while the largest contained 21.59%.
Although ten archetypes explained more variance, several other configurations contained groups with very few players.

![Archetype variance](../results/archetypes/full/archetype_variance.png)

## 10. Clustering Comparison

Clustering methods were compared using a sample of 5,000 player embeddings.

| Method | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|
| Archetypal Analysis | 0.0346 | 3.7583 | 142.64 |
| K-means++ | 0.0334 | 3.7049 | 149.52 |
| Gaussian Mixture | 0.0205 | 4.8133 | 95.77 |
| Ward | 0.0170 | 4.6368 | 103.91 |
| HDBSCAN | N/A | N/A | N/A |

Archetypal analysis achieved the highest silhouette score, while K-means++ performed better on the other two metrics.
The low silhouette scores indicate considerable overlap between player preference groups.
HDBSCAN classified all sampled players as noise, preventing calculation of its clustering scores.

## 11. Dimensionality Reduction

PCA, t-SNE, and UMAP were used to visualize player embeddings.

### Archetypal Analysis vs. PCA

| Metric | Archetypal Analysis | PCA |
|---|---:|---:|
| Effective dimensions | 5 | 5 |
| Explained variance | 22.36% | 26.12% |
| Mean squared error | 0.0231 | 0.0220 |
| Root mean squared error | 0.1520 | 0.1483 |

PCA explained more variance, while archetypal analysis provided interpretable player preference profiles.
Visualizations are available in `results/dimensionality_reduction/full/`.

## 12. TensorBoard Visualization

TensorBoard was used to display:

- Test metrics for all four recommendation models
- Final LightGCN hyperparameters
- 4,800 game embeddings with 128 dimensions
- Game titles and dominant archetype metadata

The interactive embedding projector was successfully loaded and verified.

![Game embeddings](../results/tensorboard/screenshots/full_game_embeddings.png)

Additional screenshots are available in `results/tensorboard/screenshots/`.

## 13. Failure Analysis

A recommendation was classified as unsuccessful when none of the recommended games matched a player's held-out test interactions.

### LightGCN Failure Rates

| K | Successful Players | Failed Players | Failure Rate |
|---:|---:|---:|---:|
| 10 | 43,258 | 13,133 | 23.29% |
| 20 | 47,707 | 8,684 | 15.40% |
| 50 | 51,642 | 4,749 | 8.42% |

### Model Failure Rates at K = 20

| Model | Failure Rate |
|---|---:|
| Popularity | 23.76% |
| Item-kNN | 18.99% |
| PureSVD | 20.62% |
| LightGCN | 15.40% |

LightGCN achieved the lowest failure rate among the four evaluated models.
Failure analysis also examined player activity, popularity preferences, dominant archetypes, and recommendations of popular games to light players.
Results are available in `results/failure_cases/full_cross_model/`.

## 14. Limitations and Future Improvements

- Player preference groups overlap.
- Recommendations remain biased toward popular games at smaller list sizes.
- Some players receive no successful recommendations.
- Archetypal analysis explains less variance than PCA.
- The four-model evaluation uses the saved seed-0 model artifacts.
- Complete end-to-end execution of the updated full-data pipeline has not been retested.

Future improvements may include better recommendations for players with limited gaming history, improved recommendation variety, and further evaluation across multiple training seeds.

## 15. Conclusion

EASE achieved the highest reported recommendation accuracy, while LightGCN achieved the highest catalog coverage, novelty, and personalization among the original four evaluated models.
LightGCN was selected for the web application because it supports archetype analysis and understandable player preference profiles.
Six archetypes provided balanced and interpretable player preference groups.
The evaluation also identified limitations involving overlapping player preferences, recommendation failures, and popularity bias.
These results demonstrate how ArchetypeRec combines game recommendations with understandable player preference profiles.