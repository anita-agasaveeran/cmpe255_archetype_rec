# ArchetypeRec – Experiments and Results

**Component:** Part C – Evaluation, Visualization, and Archetype Analysis

## 1. Experimental Overview

The purpose of this evaluation is to measure recommendation accuracy, model performance, player preferences, clustering quality, and recommendation diversity.
Initial experiments use a synthetic development dataset to verify the evaluation and visualization pipeline before conducting final experiments using the real Steam dataset.

## 2. Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | Synthetic |
| Players | 1,499 |
| Games | 400 |
| Embedding dimensions | 32 |
| Number of archetypes | 4 |
| Evaluation K values | 10, 20, 50 |
| Primary evaluation metric | nDCG@20 |
| Random seed | 42 |

## 3. Training Performance

The LightGCN model was trained for 10 epochs. Training loss decreased from approximately 0.6880 to 0.3207.
The best observed validation nDCG@20 was approximately 0.2181 at epoch 4.
These results demonstrate that the training process successfully learned from player-game interactions.

## 4. Model Comparison

Four recommendation models were evaluated:

- Popularity
- Item-KNN
- PureSVD
- LightGCN

### Results at K = 20

| Model | Recall | Precision | Hit Rate | nDCG |
|---|---:|---:|---:|---:|
| Popularity | 0.2550 | 0.0510 | 0.6651 | 0.1982 |
| Item-KNN | 0.3528 | 0.0719 | 0.7759 | 0.2763 |
| PureSVD | 0.2730 | 0.0585 | 0.6704 | 0.1869 |
| LightGCN | 0.3561 | 0.0727 | 0.7765 | 0.2791 |

LightGCN achieved the highest scores across the four evaluated metrics at K = 20.

## 5. Statistical Significance

Bootstrap confidence intervals and paired Wilcoxon statistical tests were implemented and verified using controlled test data.
Final statistical comparisons will be conducted once per-user recommendation metrics are available.

## 6. Player Segment Analysis

Player segmentation was implemented to evaluate recommendation performance across different activity levels, popularity preferences, and dominant archetypes.
Final segment-level results are pending integration with per-user evaluation data.

## 7. Beyond-Accuracy Evaluation

The following beyond-accuracy metrics were implemented:

- Catalog coverage
- Popularity bias
- Long-tail recommendation share
- Novelty
- Diversity
- Personalization

Final results require recommendation-level evaluation data.

## 8. Hyperparameter Tuning and Ablation Studies

Visualization and analysis functions were implemented to evaluate hyperparameter tuning and ablation experiments.
Final results will be generated using the completed experimental outputs.

## 9. Archetype Analysis

Four archetypes were identified from the synthetic LightGCN player embeddings.

### 9.1 Player Archetypes

| Archetype | Provisional Name | Dominant Players |
|---|---|---:|
| 1 | Strategy and Simulation Players | 422 |
| 2 | Sports and Puzzle Players | 402 |
| 3 | Horror and Racing Players | 353 |
| 4 | Action and RPG Players | 322 |
| **Total** | | **1,499** |

The archetype names are provisional and will be reassessed using real Steam game metadata.

### 9.2 Archetype Count and Explained Variance

Archetypal analysis was evaluated using four to eight archetypes on the same synthetic LightGCN player embeddings. All configurations used the same fitting settings without retraining the recommendation model.

| Number of Archetypes | Explained Variance |
|---:|---:|
| 4 | 82.73% |
| 5 | 84.07% |
| 6 | 84.98% |
| 7 | 85.36% |
| 8 | 85.48% |

Explained variance increased as more archetypes were introduced. However, the improvement became smaller at higher archetype counts. Increasing from four to eight archetypes improved explained variance by only 2.75 percentage points.

### 9.3 Archetype Redundancy

| Number of Archetypes | Closest-Pair Score Correlation | Top-Game Overlap |
|---:|---:|---:|
| 4 | -0.006 | 0% |
| 5 | 0.230 | 40% |
| 6 | 0.856 | 80% |
| 7 | 0.957 | 93.3% |
| 8 | 0.996 | 100% |

Additional archetypes produced increasingly similar player profiles. The closest pair of archetypes had no top-game overlap when using four archetypes, compared with 100% overlap when using eight.

### 9.4 Archetype Selection

Four archetypes were retained for the synthetic model because they provided distinct player profiles, balanced player groups, and strong explained variance of 82.73%.
These results demonstrate the importance of balancing reconstruction performance with interpretability. The final number of archetypes will be reassessed using the real Steam dataset.

## 10. Clustering Comparison

Archetypal analysis was compared with four traditional clustering methods using 1,499 player embeddings.

| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz | Coverage |
|---|---:|---:|---:|---:|
| Archetypal Analysis | 0.3446 | 1.0155 | 818.2621 | 100% |
| K-Means++ | 0.3456 | 1.0169 | 823.7663 | 100% |
| Gaussian Mixture | 0.3311 | 1.0429 | 783.2683 | 100% |
| Ward Clustering | 0.2948 | 1.1038 | 664.2463 | 100% |
| HDBSCAN | 0.4231 | 1.0199 | 343.0740 | 27.95% |

Archetypal analysis achieved competitive clustering performance while supporting multiple preference memberships for each player.
K-Means++ achieved the highest Silhouette and Calinski–Harabasz scores among methods with complete player coverage.
HDBSCAN classified 1,080 players as noise. Its internal clustering scores were calculated using only the remaining 419 players.

### Elbow Analysis

Cluster counts from 2 to 10 were evaluated using K-Means++. Four clusters achieved the strongest internal clustering metrics among the tested configurations.

## 11. Dimensionality Reduction

PCA, t-SNE, and UMAP were applied to the 32-dimensional LightGCN player embeddings to visualize player preferences and evaluate lower-dimensional representations.
All three methods used the same 1,499 synthetic players and dominant archetype labels to ensure consistent comparisons.

### 11.1 PCA Explained Variance

| Number of Components | Cumulative Explained Variance |
|---|---:|
| 1 | 40.29% |
| 2 | 65.52% |
| 3 | 83.81% |
| 4 | 87.88% |
| 8 | 90.47% |
| 10 | 91.58% |

The first three PCA components retained approximately 83.81% of the original embedding variance.
Three components were required to retain at least 80% of the variance, eight components were required for 90%, and eighteen components were required for 95%.

### 11.2 Player Embedding Projections

PCA, t-SNE, and UMAP successfully generated two-dimensional representations of all 1,499 synthetic players.
Each player was colored according to their dominant archetype to support visual analysis of player preference relationships.
These projections provide complementary views of the embedding structure but do not independently establish clustering quality or recommendation accuracy.

### 11.3 Archetypal Analysis vs. PCA

Four archetypes were compared with three PCA components because four archetype memberships have at most three independent affine dimensions.

| Metric | Archetypal Analysis | PCA |
|---|---:|---:|
| Effective Dimensions | 3 | 3 |
| Explained Variance | 82.73% | 83.81% |
| Mean Squared Error | 0.003523 | 0.003304 |
| Root Mean Squared Error | 0.059357 | 0.057478 |
| Mean Reconstruction Error | 0.328864 | 0.318077 |

PCA achieved slightly better reconstruction performance. However, archetypal analysis retained a comparable amount of variance while providing interpretable player preference memberships.
The difference in explained variance was approximately 1.08 percentage points.

### 11.4 Generated Visualizations

The following figures were generated:

- PCA explained variance
- PCA player projection
- t-SNE player projection
- UMAP player projection
- Dimensionality reduction comparison
- Archetypal analysis vs. PCA reconstruction comparison

All figures and supporting CSV files are stored in `results/dimensionality_reduction/synthetic/`.

### 11.5 Limitations

These results are based on synthetic development data. Final conclusions will require evaluation using the real Steam dataset.

## 12. TensorBoard Embedding Visualization

The TensorBoard Embedding Projector was implemented to provide an interactive visualization of game embeddings generated by LightGCN.

### 12.1 Experimental Setup

- Dataset: Synthetic Steam dataset
- Games analyzed: 400
- Original embedding dimensions: 32
- TensorBoard version: 2.22.0
- Metadata fields: 10

### 12.2 Visualization Results

All 400 game embeddings were successfully loaded into the TensorBoard Embedding Projector.
The three-dimensional PCA visualization retained approximately 84.7% of the original game embedding variance.
The projector supports interactive exploration, game title searches, metadata-based coloring, nearest-neighbor analysis, and dimensionality reduction methods.
Game archetype affinities were included as metadata to support the interpretation of game relationships.

### 12.3 Generated Artifacts

- TensorBoard projector configuration
- Game embedding tensors
- Game metadata
- TensorBoard event logs

The generated artifacts are stored in `results/tensorboard/synthetic/`.

### 12.4 Limitations

The current visualization uses synthetic development data. Final analysis will require game embeddings generated from the real Steam dataset.
Pending implementation and evaluation.

## 13. Failure Case Analysis

Failure case analysis was conducted to identify weaknesses in the LightGCN recommendation model. A recommendation was classified as unsuccessful when none of the recommended games matched a player's held-out test interactions.
The evaluation included 1,499 synthetic players, 400 games, and 74,950 ranked recommendations. All 12 reconstructed ranking metrics matched the original model evaluation results.

### 13.1 Recommendation Failure Rates

| K | Successful Players | Failed Players | Failure Rate |
|---|---:|---:|---:|
| 10 | 992 | 507 | 33.82% |
| 20 | 1,164 | 335 | 22.35% |
| 50 | 1,330 | 169 | 11.27% |

The failure rate decreased as the number of recommended games increased. Increasing K from 10 to 50 reduced recommendation failures by approximately 66.67%.

### 13.2 Failure Rates by Player Activity

| Player Segment | Players | Failed Players | Failure Rate |
|---|---:|---:|---:|
| Light | 408 | 189 | 46.32% |
| Moderate | 700 | 123 | 17.57% |
| Heavy | 391 | 23 | 5.88% |

Light players experienced the highest failure rate, while heavy players experienced the lowest. These results suggest that players with limited interaction history are more difficult to provide relevant recommendations for.

### 13.3 Failure Rates by Popularity Preference

| Player Segment | Failure Rate |
|---|---:|
| Mainstream | 41.87% |
| Mixed | 14.44% |
| Niche | 18.62% |

Mainstream players experienced the highest failure rate in the synthetic evaluation, while players with mixed preferences experienced the lowest.

### 13.4 Failure Rates by Dominant Archetype

| Archetype | Players | Failure Rate |
|---|---:|---:|
| Archetype 1 | 422 | 25.83% |
| Archetype 2 | 402 | 21.14% |
| Archetype 3 | 353 | 20.40% |
| Archetype 4 | 322 | 21.43% |

Archetype 1 experienced the highest failure rate, while Archetype 3 experienced the lowest. Differences between archetypes were smaller than differences between player activity segments.

### 13.5 Popularity Bias Among Light Players

| Metric | Result |
|---|---:|
| Total light players | 408 |
| Players with unsuccessful recommendations | 189 |
| Players receiving only popular games | 238 |
| Players experiencing both conditions | 116 |
| Popular-only recommendation rate | 58.33% |
| Failure and popular-only rate | 28.43% |
| Average popular-game share | 93.53% |

Popular games were defined as the top 20% of the game catalog based on training interaction counts.
The results show that recommendations for light players were heavily concentrated among popular games. Improving recommendation diversity may help address this limitation.

### 13.6 Successful and Unsuccessful Players

| Recommendation Outcome | Players | Average Training Games |
|---|---:|---:|
| Successful | 1,164 | 17.95 |
| Unsuccessful | 335 | 12.20 |

Successful players had more training interactions on average than unsuccessful players. This suggests that additional player history may help improve recommendation performance.

### 13.7 Generated Results

Six CSV tables and seven visualizations were generated and stored in:

`results/failure_cases/synthetic/`

The evaluation included recommendation failure rates, player activity, popularity preferences, dominant archetypes, popularity bias, and individual failure cases.

### 13.8 Limitations

These findings are based on synthetic data and the LightGCN model only. Additional evaluation using real Steam data and other recommendation models is required before drawing broader conclusions.
Future improvements may include better recommendations for players with limited interaction history, increased recommendation diversity, and reduced dependence on popular games.

## 14. Conclusion

Initial synthetic experiments demonstrate that the evaluation pipeline supports recommendation analysis, clustering comparisons, and interpretable player profiling.
Final conclusions will be based on experiments conducted using the real Steam dataset.