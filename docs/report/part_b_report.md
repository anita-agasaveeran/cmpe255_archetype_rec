# ArchetypeRec, Part B: Modeling and Experiments

**CMPE 255 Data Mining, Fall 2026.** Anita Agasaveeran (Part B: modeling and experiments).
Built 2026-12-12 from `docs/report/methods.md` and `docs/report/experiments_part_b.md` by
`scripts/build_part_b_report.py`; edit those files, not this one.

## Summary

ArchetypeRec recommends Steam games with LightGCN, a graph model that learns a vector for
every player and game, and describes each player as a mix of a few archetypes found by
archetypal analysis. Part B covers the models, the experiments that justify each design
choice, hyperparameter tuning, and what the player vectors make possible.

- **Model comparison (full data, 56,391 players, 4,800 games, 3 seeds).** Tuned LightGCN
  reaches 0.330 test nDCG@20, ahead of item-kNN (0.290), PureSVD (0.276) and popularity
  (0.250) in every seed. EASE, a closed-form item-item model, is more accurate (0.354) but
  has no player vectors, so LightGCN is the served model.
- **Ablations.** Graph propagation is what makes LightGCN work: without it (0 layers, plain
  matrix factorization) nDCG@20 falls by 0.044. NGCF-style weight matrices and
  non-linearities, popularity-weighted negatives and BCE loss all hurt.
- **Tuning.** 60 Optuna trials on validation; L2 regularization and learning rate explain
  most of the variation. Tuning adds 0.011 nDCG@20 and lowers catalogue coverage from 53% to
  36%.
- **Beyond accuracy.** New visitors get a vector from three games (0.384 nDCG@20, ahead of
  popularity and EASE); every recommendation's score splits exactly by archetype; and
  diversity re-ranking raises coverage from 36% to 43% at no measurable accuracy cost.

## Contents

1. Methods
2. Experiments and results
3. References

## 1. Methods

### What existed before this project

The project extends a base repository shared with another course: the data pipeline (Steam
parsing, cleaning, per-user split), the popularity, item-kNN, PureSVD and LightGCN models, the
archetypal-analysis solver (from our CMPE 255 short-story repository) and the REST API. The
work described below is new for this project: per-user evaluation and the results layout, the
design-choice and augmentation options of LightGCN, the multi-seed ablation runner and study,
validation-only hyperparameter tuning, the EASE and association-rule recommenders (the
latter with per-archetype mining), recommendations for new users (fold-in), per-recommendation
explanations by archetype, and diversity re-ranking.

### Problem formulation

We observe implicit feedback: for each player u, the set of games they have played for at
least 30 minutes, written as a binary matrix R (users × games). A non-played game is
unknown, not negative. The task is top-K recommendation: for each player, rank every game
they have not interacted with in training so that their held-out games appear near the top.
Every model below produces a score s(u, i) for each player-game pair and is evaluated on the
same ranked lists.

### Baselines

- **Popularity** ranks games by how many training players own them. It is the floor every
  personalized model must beat, and on this popularity-heavy data it is a strong one.
- **Item-kNN** computes cosine similarity between games' ownership vectors, keeps each
  game's top n neighbours, and scores a game by its summed similarity to the player's games.
- **PureSVD** (Cremonesi et al., 2010) takes a truncated SVD of R, R ≈ U Σ Vᵀ, and scores by
  the rank-d reconstruction. Player vectors are UΣ and game vectors V.
- **EASE** (Steck, 2019) is a closed-form item-item model. It learns a game × game weight
  matrix B that rebuilds each library from the other games in it,
  min ‖R − RB‖² + λ‖B‖² with diag(B) = 0, so a game cannot predict itself. The solution is
  P = (RᵀR + λI)⁻¹ and B_ij = −P_ij / P_jj, and a player's scores are their row of RB. Unlike
  item-kNN's cosine similarities, the weights are fitted jointly, so two games that are always
  owned together do not both count fully. Training is one inverse of a 4,800 × 4,800 matrix
  (about a second on a CPU); λ is tuned on validation. EASE has no player vectors, so it
  cannot be explained with archetypes, remixed, or folded in the way LightGCN is, though it
  can score a new visitor directly from their listed games.
- **Association rules.** This applies the frequent-pattern mining from the course. Each
  player's library is a transaction, and FP-Growth (Han et al., 2000; mlxtend) mines game sets
  owned by at least a minimum share of players. Rules A ⇒ b with sufficient confidence are
  kept, where confidence(A ⇒ b) = support(A ∪ {b}) / support(A). A game is scored by the
  maximum (or sum) of the confidence (or lift) of the rules whose left side the player owns.
  Games that no rule reaches fall back to popularity. Following the lecture's "segment, then
  mine" approach, we also mine rules **per archetype**: players are grouped by their
  dominant archetype from a trained LightGCN run, and each player is scored with their own
  group's rules. To avoid leaking test games into the segments, the segmenting run must use
  the same split, and training refuses one that does not. Every rule is stored, so the rule
  behind a recommendation ("you play Counter-Strike; 53% of its players also play Left 4
  Dead 2") is its explanation.

### LightGCN

LightGCN (He et al., 2020) learns an embedding e⁽⁰⁾ for every player and game and smooths
it over the bipartite ownership graph with adjacency A = [[0, R], [Rᵀ, 0]]:

  E⁽ˡ⁺¹⁾ = Â E⁽ˡ⁾,  Â = D^(−1/2) A D^(−1/2),  e = (1 / (L + 1)) Σₗ₌₀..L e⁽ˡ⁾,

where D is the degree matrix. The score is s(u, i) = e_u · e_i. Unlike GCN or NGCF (Wang et al.,
2019), there are no per-layer weight matrices and no non-linearities. The model is therefore
linear in the layer-0 embeddings, and that linearity is what lets a player's final vector be
decomposed into archetypes and remixed.

**Loss.** We use Bayesian Personalized Ranking (Rendle et al., 2009). Each epoch visits every
training pair (u, i) once, pairs it with a game j drawn uniformly from those u does not own,
and minimizes

  L = −(1/|B|) Σ log σ(e_u · e_i − e_u · e_j) + λ (‖e⁽⁰⁾_u‖² + ‖e⁽⁰⁾_i‖² + ‖e⁽⁰⁾_j‖²) / (2|B|)

over mini-batches B. As in LightGCN, the L2 penalty applies only to the layer-0 embeddings of
the players and games in the batch. The pairwise objective asks only that played games outrank
unplayed ones, which suits implicit feedback where absence is not evidence of dislike.

**Optimization.** We use Adam, initialize embeddings from N(0, 0.1²), and propagate the full
graph for every batch. Every few epochs the model ranks the validation split. Training stops
after three evaluations without improvement in validation nDCG@20, and the best checkpoint is
kept. On the full data, before tuning, validation nDCG peaked at epoch 25 and then fell while
the training loss kept dropping. This overfitting is why regularization became the first
target for tuning; with the tuned settings, the full-data model keeps improving until about
epoch 73.

**Design alternatives.** To test LightGCN's design rather than take it on trust, each
simplification can be undone individually through configuration:

- the loss: pointwise binary cross-entropy on the same triples,
  −log σ(e_u·e_i) − log(1 − σ(e_u·e_j)), instead of BPR;
- a learned d × d weight matrix per layer, E⁽ˡ⁺¹⁾ = Â E⁽ˡ⁾ Wₗ;
- a LeakyReLU non-linearity (slope 0.2) after each layer; together with the weight matrices
  this is an NGCF-style layer;
- left (random-walk) normalization Â = D⁻¹A, under which each node averages its neighbours;
- the last layer E⁽ᴸ⁾ instead of the mean over layers;
- depth (0 to 4 layers; 0 layers is matrix factorization trained with BPR) and embedding size.

With the default settings, training produces exactly the same vectors as the original model.
We verified this, so every alternative is a controlled change.

### Augmentation

Image-style augmentation (crops, flips, noise) has no meaning for an ownership graph. Instead
we augment the graph and the training signal:

- **Edge dropout** (DropEdge, Rong et al., 2020; the edge-dropout view of SGL, Wu et al.,
  2021). Each epoch the propagation graph keeps a random 1 − p of the training edges and is
  renormalized. Every played game remains a BPR positive, so the model must also predict
  games whose edges it did not see during propagation. Validation, test and the exported
  vectors use the full graph.
- **Popularity-weighted negatives.** The negative j is drawn with probability proportional
  to count(j)^0.75, as in word2vec, rather than uniformly, so popular games are pushed down
  harder to counter popularity bias.

### Hyperparameter tuning

Tuning uses Optuna (Akiba et al., 2019) and selects on **validation nDCG@20 only**; the test
split is never read during tuning.

- **LightGCN.** We use the TPE sampler (multivariate, 10 random start-up trials) and a median
  pruner. At every evaluation epoch the trial reports its validation score, and a trial below
  the median of earlier trials at the same epoch is stopped. The search space is dimension
  {32, 64, 128, 256}, 1-4 layers, learning rate 10⁻⁴ to 10⁻² and λ 10⁻⁶ to 10⁻² (both on a log
  scale), batch size {1024, 2048, 4096}, and edge dropout 0 to 0.3. We ran 60 trials of up to
  120 epochs each with early stopping.
- **Baselines.** These are tuned as well, so the comparison is fair. Their spaces are small
  enough to search exhaustively: PureSVD rank 2 to 64 in steps of 2, item-kNN neighbours
  {20, 50, 100, 200, 400}, and for association rules 96 combinations of minimum support,
  minimum confidence, rule length, scoring metric and aggregation.
- **Reporting.** Every trial is stored in a resumable SQLite study and logged to
  TensorBoard's HParams dashboard. We estimate parameter importance with fANOVA.
- **Confirmation.** The selected setting is then compared with the previous default **on
  test** over three seeds with paired splits, and only after selection. This guards against a
  setting that won on validation by chance.

### Experimental protocol

- **Split.** The data has no timestamps, so each player's games are split at random: 70%
  train, 10% validation, 20% test, with at least one training game per player.
- **Metrics.** Models rank the full catalogue: every game unseen in training is a candidate,
  since sampled-negative evaluation can misorder models (Krichene and Rendle, 2020). We report
  recall@K, precision@K, hit rate, nDCG@K and MRR, plus catalogue coverage@K, the share of
  games appearing in anyone's top K, as a measure of popularity bias. Metrics are kept per
  player, so they can be broken down by library size and compared with paired tests.
- **Ablations.** Every variant is trained with three seeds, and each seed fixes both the
  split and the model initialization. Variants that share a seed share the split, so they are
  compared with the default **seed by seed**; we report the mean and standard deviation of
  the paired difference. Paired differences are much tighter than the spread across seeds
  (often ±0.001 against ±0.007), which separates small real effects from split noise.
  Variants that change data cleaning alter the test set itself; they are reported separately
  and not compared directly.

### Archetypes and explanations

Archetypal analysis (Cutler and Breiman, 1994) finds K archetypes: convex combinations of
players that lie on the boundary of the data. Each player is approximated as a convex mix of
the archetypes, u ≈ Σₖ sₖ aₖ with sₖ ≥ 0 and Σ sₖ = 1. We fit it on the LightGCN player vectors
after subtracting the mean player vector. Because the method is translation-equivariant,
centring leaves the weights and the fit unchanged. It does change how archetypes are
described: each archetype's top games are then what distinguishes it from the average player
(largest correlation between archetype score profiles 0.05 centred against 0.54 uncentred).
Each archetype is described by its highest-scoring games and over-represented tags. A player
can be **remixed** by moving their weights from s to a target w: the vector moves by (w − s)A
and the list is re-ranked.

**Explaining a recommendation.** A player's vector splits into the average player c, their
archetype mix and what the mix leaves out: x = c + Σₖ sₖ aₖ + r. A game's score is the dot
product v · x, which is linear in x, so it splits exactly into v · c (what any player would
get, which is why broadly liked games score high), one term sₖ (aₖ · v) per archetype, and
v · r (the player's taste that the archetypes miss). The terms add up to the score, so the app
can say which archetype a game comes from: the one adding most. Remixed lists are explained
with the target weights, and new visitors with their folded-in ones.

### New players (fold-in)

A visitor who is not in the training data lists a few games they play, and we build a vector
for them from those games' fixed vectors, without retraining. The vector starts at the mean
of the listed games' vectors. It is then refined with Adam steps of the model's own BPR loss
on that vector alone, using the listed games as positives, plus a pull toward the mean with
weight prior/n² for n listed games. The pull keeps a three-game input from overfitting and
fades as more games are listed. The number of steps, learning rate, L2 weight and prior are
tuned with Optuna on training players' validation games, with the trained game vectors fixed
(served: 400 steps, learning rate 0.011, L2 weight 0.026, prior 1.3). The visitor then gets recommendations, archetype weights
(by solving the same convex weight problem) and remixes like any training player. We
evaluate fold-in on Part A's cold-start split: 10% of players are left out of training
entirely, and each is folded in from 3, 5, 10 or all of a random half of their games while
the other half is ranked. As a second check that needs no extra training run, we also
rebuild the vectors of training players from their training games.

### Diversity re-ranking

Tuning for nDCG favours popular games and lowers catalogue coverage, so we test re-ranking
each player's list with maximal marginal relevance (MMR; Carbonell and Goldstein, 1998). The
player's top 100 games are re-ordered greedily: the next game is the candidate maximizing

(1 − λ) · rel(i) − λ · max over picked j of sim(i, j),

where rel is the model's score rescaled to [0, 1] within the player's candidates and the
diversity weight λ ∈ [0, 1] trades relevance for variety (λ = 0 keeps the model's order). We
compare two similarities. **Vector similarity** is the cosine of the model's game vectors:
games played by the same people count as alike, so a diverse list spans more audiences.
**Tag similarity** is the Jaccard overlap of two games' genre and tag sets: a diverse list
spans more kinds of game, as a player would describe them. Re-ranking is evaluated on the
served model's test set against the un-reranked lists (paired, per player), and λ is the
largest value whose change in nDCG@20 has a confidence interval that includes zero. Success is
judged on measures that neither similarity optimizes: catalogue coverage and the share of the
100 most popular games in the lists. Tag distance within a list is also reported, but tag
similarity optimizes it by construction.

## 2. Experiments and results

All numbers in this part are test metrics on the dev sample (4,228 players, 1,639 games)
over 3 seeds, unless marked otherwise. Δ is the paired difference from the reference model,
computed seed by seed on identical splits (mean ± std over seeds). Sections 2.10 to 2.12 are on
the full data. Each subsection states the takeaway, the numbers behind it, and the file they
come from under `results/`.

### 2.1 Model comparison (after tuning every model)

**Takeaway.** Tuned LightGCN beats every tuned baseline. Its lead over the best baseline is
+0.037 nDCG@20, and the 95% interval of the per-player paired difference excludes zero by a
wide margin.

| Model | nDCG@20 | Recall@20 | Coverage@20 |
|---|---|---|---|
| LightGCN (tuned) | 0.329 ± 0.006 | 0.401 | 0.47 |
| LightGCN (before tuning) | 0.318 ± 0.007 | 0.389 | 0.53 |
| item-kNN (tuned) | 0.292 ± 0.005 | 0.354 | 0.20 |
| association rules (tuned) | 0.292 ± 0.004 | 0.355 | 0.09 |
| PureSVD (tuned) | 0.275 ± 0.004 | 0.340 | 0.08 |
| popularity | 0.255 ± 0.005 | 0.309 | 0.04 |

Paired per-player differences, seed 0, 95% bootstrap interval: LightGCN minus item-kNN +0.038
(+0.035 to +0.042); minus popularity +0.076 (+0.071 to +0.081); tuned minus untuned LightGCN
+0.010 (+0.007 to +0.013).

- **Significance:** run a paired Wilcoxon test or bootstrap on `per_user/` tables of the same
  seed (rows match by `user_index`).
- **Source:** `results/ablations/tuned_{lightgcn,itemknn,svd}_dev/` and
  `results/ablations/assoc_dev/`. Popularity was computed separately with the same seeds; the
  full-data study (section 2.10) includes it.

### 2.2 What makes LightGCN work: graph propagation

**Takeaway.** Propagation is the core of the model. Without it (0 layers, i.e. matrix
factorization with BPR) nDCG@20 falls by 0.044 and coverage by 0.16. Each extra layer helps
less than the previous one.

| Layers | Δ nDCG@20 | Coverage@20 | Best epoch |
|---|---|---|---|
| 0 (MF + BPR) | −0.044 ± 0.001 | 0.37 | 8 |
| 1 | −0.011 ± 0.001 | 0.47 | 16 |
| 2 | −0.004 ± 0.001 | 0.48 | 25 |
| 3 (default) | — (0.318) | 0.53 | 41 |
| 4 | +0.002 ± 0.001 | 0.58 | 68 |

- **Source:** `results/ablations/dev/summary.csv`, rows `layers_*`.

### 2.3 LightGCN's design choices, tested one at a time

**Takeaway.** Each of LightGCN's simplifications holds up on this data. The only one with a
real trade-off is normalization.

| Variant (undoes one choice) | Δ nDCG@20 | Coverage@20 | What it shows |
|---|---|---|---|
| BCE loss instead of BPR | −0.004 ± 0.002 | 0.45 | pairwise loss fits implicit feedback better |
| weight matrix per layer | −0.023 ± 0.007 | 0.42 | extra parameters on ID embeddings hurt |
| LeakyReLU per layer | +0.001 ± 0.001 | 0.47 | non-linearity adds nothing |
| both (NGCF-style) | −0.024 ± 0.008 | 0.39 | the weight matrices are the harmful part |
| left normalization D⁻¹A | −0.005 ± 0.001 | **0.64** | slightly less accurate, far broader |
| last layer instead of mean | −0.032 ± 0.001 | 0.17 | over-smoothing collapses lists onto popular games |

- BCE, the weight matrices and left normalization are worse on every seed.
- Symmetric normalization makes a popular game's propagated vector grow with its degree, so
  it scores higher. Popularity is predictive here, so the symmetric form wins on nDCG and
  loses on coverage.
- **Source:** `results/ablations/dev/summary.csv`, rows `loss_bce`, `transform`,
  `leaky_relu`, `ngcf_style`, `norm_left`, `combine_last`.

### 2.4 Augmentation, regularization and size

| Variant | Δ nDCG@20 | Note |
|---|---|---|
| edge dropout 0.1 | −0.000 ± 0.001 | no effect at the original regularization |
| edge dropout 0.2 | +0.001 ± 0.001 | |
| popularity-weighted negatives | −0.041 ± 0.004 | peaks at epoch 8; fights a real popularity signal |
| reg 1e-5 | −0.004 ± 0.003 | |
| reg 1e-3 | **+0.008 ± 0.002** | the one clear win; still improving at 80 epochs |
| dim 32 | −0.005 ± 0.001 | |
| dim 128 | +0.002 ± 0.000 | |

**Takeaway.** Regularization was the lever, as the full-data overfitting suggested, and
tuning confirmed it. Edge dropout had no effect on its own. It did appear in every top tuned
trial, alongside much stronger regularization.

- **Source:** `results/ablations/dev/summary.csv`.

### 2.5 Hyperparameter tuning

**Setup.** Optuna TPE with a median pruner, 60 LightGCN trials selected on **validation**
nDCG@20 (39 were pruned early), plus exhaustive grids for the baselines. The test set was
used only afterwards, to confirm the winner against the old default with 3 paired seeds.

**Takeaway.** Tuning added +0.011 nDCG@20 to LightGCN, +0.027 to PureSVD and +0.004 to
item-kNN, and the ranking of the models did not change. The best LightGCN region is broad:
the five best trials all used dim 128, 2 layers, batch 4096, lr 7.9e-3 to 9.5e-3 and reg
2.0e-3 to 3.9e-3.

| Parameter | fANOVA importance |
|---|---|
| reg | 0.41 |
| lr | 0.25 |
| layers | 0.19 |
| edge_dropout | 0.12 |
| dim | 0.02 |
| batch_size | 0.01 |

| Model | Validation nDCG@20, default → tuned | Test nDCG@20, default → tuned | Δ test (paired) |
|---|---|---|---|
| LightGCN | 0.233 → 0.245 | 0.318 → 0.329 | +0.011 ± 0.001 |
| PureSVD (rank 8 → 4) | 0.186 → 0.206 | 0.249 → 0.275 | +0.027 ± 0.002 |
| item-kNN (100 → 400 neighbours) | 0.211 → 0.214 | 0.287 → 0.292 | +0.004 ± 0.001 |

- **Caveats to state:** the pruner compares trials at the same epoch, so slow-learning
  settings (low learning rate) were cut early (27 of the 39 pruned at epoch 12) and are
  under-explored. Tuning for nDCG lowered LightGCN's coverage from 0.53 to 0.47.
- **Source:** `results/tuning/{lightgcn,svd,itemknn,assoc}_dev/` and
  `results/ablations/tuned_*_dev/summary.csv`.

### 2.6 Association rules: the frequent-pattern baseline

**Takeaway.** Tuned rules (one game ⇒ one game, scored by maximum confidence) tie with
item-kNN, as expected: such a rule is a directional co-ownership similarity. Two-game rules
did not help. Mining rules per archetype trades accuracy for a large gain in coverage.

| Variant | nDCG@20 | Δ (paired) | Coverage@20 |
|---|---|---|---|
| tuned global rules | 0.292 ± 0.004 | — | 0.09 |
| + two-game antecedents | 0.287 ± 0.004 | −0.005 ± 0.000 | 0.09 |
| untuned (support 0.02, length 3, sum) | 0.273 ± 0.004 | −0.019 ± 0.001 | 0.04 |
| per archetype, tuned settings | 0.278 ± 0.005 | −0.014 ± 0.001 | **0.36** |
| per archetype, untuned settings | 0.285 ± 0.005 | −0.006 ± 0.001 | 0.09 |
| item-kNN (reference) | 0.292 ± 0.005 | +0.000 ± 0.001 | 0.20 |

- Segmenting helps the untuned configuration (+0.012 over the same settings mined
  globally) but hurts the tuned one. The settings were tuned for global rules only.
- **Example explanation for the qualitative part:** "Left 4 Dead 2, because you play
  Counter-Strike (confidence 0.53)".
- **Source:** `results/ablations/assoc_dev/summary.csv`; rules with titles in each run's
  `rules.parquet`.

### 2.7 New players (fold-in)

**Takeaway.** A visitor who lists 3 games already beats popularity, and from 10 games the
BPR fold-in is close to a fully trained player. The pull toward the mean vector is what makes
the 3-game case work.

| Games given | popularity | item-kNN | mean | BPR fold-in | learned vectors |
|---|---|---|---|---|---|
| 3 | 0.254 | 0.246 | 0.277 | **0.278** | |
| 5 | 0.254 | 0.266 | 0.280 | **0.288** | |
| 10 | 0.254 | 0.279 | 0.281 | **0.300** | |
| all (median 19) | 0.254 | 0.286 | 0.281 | **0.318** | 0.317 |

The folded-in player's main archetype matches the learned one for 87% of players from all
their games and 55% from 3 games. This evaluation is optimistic, because the game vectors saw
these players during training.

**Players the model never saw (full data).** With Part A's cold-start split
(`split.cold_user_frac: 0.1`), 5,639 players are left out of training entirely. Each gives
the model half of their games (median 13) and the other half is ranked, with every given
game excluded. Test nDCG@20, tuned LightGCN:

| Games given | popularity | item-kNN | mean | BPR fold-in |
|---|---|---|---|---|
| 3 | 0.352 | 0.371 | 0.383 | **0.384** |
| 5 | 0.352 | 0.387 | 0.386 | **0.393** |
| 10 | 0.352 | 0.397 | 0.387 | **0.407** |
| all given (median 13) | 0.352 | 0.401 | 0.386 | **0.427** |

- **BPR fold-in is the best method for a real new player at every input size.** Paired
  bootstrap over players, BPR minus item-kNN: +0.013 (+0.010 to +0.015) from 3 games, +0.010
  (+0.008 to +0.013) from 10, +0.027 (+0.024 to +0.029) from all; minus popularity +0.032
  (+0.030 to +0.035) from 3 games and +0.076 (+0.072 to +0.079) from all.
- **From 3 games the BPR steps add almost nothing over the mean** (+0.001, −0.001 to +0.002):
  the pull toward the mean dominates, as intended.
- **The BPR settings were tuned for this model** (Optuna, 40 trials on training players'
  validation games, so these test numbers stay untouched): `steps` 400, `lr` 0.011, `reg`
  0.026, `prior` 1.3, against 200, 0.01, 0.03 and 3 chosen on the pre-tuning dev model.
  Tuned minus old, paired 95% CI: +0.013 (+0.011 to +0.014) from all given games, +0.007
  (+0.005 to +0.008) from 10, −0.001 (−0.002 to +0.000) from 3. A weaker pull toward the mean
  is most of the gain (`prior` importance 0.72).
- **The absolute values are higher than other tables' because half of each library is
  hidden** (13 games per player rather than 20%), so only the methods should be compared.
- **Holding out 10% of players costs the rest nothing:** the remaining players score 0.330,
  as in the served run.
- **The warm stand-in nearly matches the learned vectors again:** from all training games
  BPR fold-in gives 0.325 against 0.330 (0.306 with the old settings; dev: 0.318 vs 0.317).
- **Source:** `results/fold_in/lightgcn_cold.csv` (tuned settings),
  `lightgcn_cold_dev_settings.csv` (old settings) and `lightgcn_dev_cold.csv` (dev sample);
  the search in `results/tuning/fold_in_lightgcn_cold/`; CIs in `results/cold_full_ci.txt`
  (old settings: `cold_full_ci_dev_settings.txt`).

- **Source:** `results/fold_in/<run>.csv` (from the split-42 dev comparison run).

### 2.8 Failure modes: players with small libraries

| Known games | Players per seed | LightGCN nDCG@20 | item-kNN | No hit in top 20 (LightGCN) |
|---|---|---|---|---|
| ≤ 5 | 261 | 0.307 | 0.295 | 45% |
| 6-10 | 714 | 0.293 | 0.271 | 39% |
| 11-20 | 1,130 | 0.329 | 0.291 | 17% |
| 21-50 | 1,454 | 0.336 | 0.295 | 5% |
| > 50 | 669 | 0.360 | 0.308 | 1% |

**Takeaway.** Quality rises with library size, and LightGCN's lead over item-kNN grows from
+0.012 for the lightest players to +0.052 for the heaviest. Light players also hold fewer test
games, so a miss is likelier.

- **Source:** `per_user/` tables, column `n_seen` (training + validation games).

### 2.9 Data-cleaning variants (different test sets)

These change which players, games or positives exist, so their test sets differ and they
cannot be compared directly with the default. Report them as context, not as wins or losses.
Counting every owned game raises nDCG (0.351) but lowers recall (0.364 vs 0.389). Stricter
thresholds shrink the catalogue, which makes coverage easy. The outlier-removal ablation is
only meaningful on the full data and is part of `configs/final.yaml`.

### 2.10 Full data: the headline results

`configs/final.yaml`: tuned LightGCN, the tuned baselines, the pre-tuning settings (to check
that the dev tuning carries over) and cleaning without outlier removal, on the full data
(56,391 players, 4,800 games), 3 seeds with paired splits. Trained on an Apple M4 Pro GPU
(PyTorch MPS, 27 s per epoch, about 2 hours per seed); all models of a seed ran on the same
machine.

| Model | nDCG@20 | Recall@20 | Coverage@20 | Δ nDCG@20 (paired, 3 seeds) | Seed-0 paired 95% CI |
|---|---|---|---|---|---|
| **LightGCN, tuned** | **0.330 ± 0.001** | **0.397** | 36.3% | | |
| LightGCN, pre-tuning | 0.319 ± 0.001 | 0.385 | 52.6% | −0.011 ± 0.001 | −0.013 to −0.011 |
| EASE, tuned (λ 300, added later) | 0.354 ± 0.001 | 0.422 | 26.9% | +0.024 ± 0.001 | +0.022 to +0.024 |
| item-kNN, tuned | 0.290 ± 0.001 | 0.348 | 18.7% | −0.040 ± 0.001 | −0.042 to −0.039 |
| item-kNN, pre-tuning | 0.286 ± 0.001 | 0.340 | 18.5% | −0.044 ± 0.001 | |
| PureSVD, tuned | 0.276 ± 0.001 | 0.335 | 2.9% | −0.054 ± 0.000 | −0.056 to −0.053 |
| PureSVD, pre-tuning | 0.250 ± 0.001 | 0.315 | 4.6% | −0.080 ± 0.001 | |
| popularity | 0.250 ± 0.001 | 0.301 | 1.4% | −0.080 ± 0.000 | −0.081 to −0.078 |
| *no outlier removal (different test set)* | 0.329 ± 0.002 | 0.396 | 34.5% | *−0.001 ± 0.002, approximate* | |

**Takeaways.**

- **EASE beats LightGCN on accuracy.** The closed-form item-item model, tuned on validation
  (λ = 300 on both the dev sample and the full data), leads tuned LightGCN by +0.024 nDCG@20
  in every seed and every library-size group (+0.016 to +0.030), trains in about a second,
  and covers less of the catalogue (27% vs 36%). LightGCN remains the served model only
  because archetypes, remixes and fold-in need a vector per player, which EASE does not have
  (see `docs/design_choices.md`).
- **For new visitors EASE needs a full library.** Scoring the 5,639 cold-start players
  straight from their given games, EASE beats BPR fold-in from all of them (0.441 vs 0.427,
  +0.014, +0.010 to +0.017) but loses from 10 (−0.013), 5 (−0.044) and 3 games (−0.072,
  0.311, below popularity's 0.352). Source: `scripts/ease_cold_check.py`,
  `results/ease_cold_check.txt`.
- **The model ranking holds at full scale.** Tuned LightGCN leads tuned item-kNN by +0.040
  (14%) and popularity by +0.080 (32%), with paired intervals that exclude zero in every
  seed. Per player, LightGCN beats item-kNN for 54% and loses for 28%.
- **The dev-sample tuning transfers.** Full-data gains match the dev gains almost exactly:
  LightGCN +0.011 (dev +0.011), PureSVD +0.026 (dev +0.027), item-kNN +0.004 (dev +0.004).
  So does the lead over item-kNN (+0.040 against +0.037 on dev). The dev sample was a fair
  place to tune.
- **Accuracy came at the cost of coverage.** Tuning cut LightGCN's catalogue coverage from 53%
  to 36% (dev: 53% to 47%). The report should state this trade-off next to the accuracy
  gain.
- **Regularization fixed the overfitting.** Pre-tuning LightGCN peaks at epoch 28 on average
  and then degrades; tuned LightGCN keeps improving until epoch 73.
- **Outlier removal does not matter for accuracy.** −0.001 ± 0.002 on its own, slightly
  larger test set (56,480 players, 5,001 games), so the comparison is approximate.
- **Library size.** nDCG@20 rises from 0.286 (≤ 5 known games) to 0.355 (> 50). LightGCN's
  lead over item-kNN rises from +0.002 to +0.057 across the same groups (section 2.8 has the
  dev version).
- **Archetypes need the most distinctive players left out.** On the tuned vectors, K = 6
  explained 15.7% of variance (28.6% before tuning): two broad archetypes led for 93% of
  players and three niches (WWII tactics, VR, classic shooters) for under 0.1% each,
  because FurthestSum starts archetypes at the outermost players. Leaving the 1% furthest
  from the average out of the fit (`archetypes.trim: 0.01`, now the default) fixes it at
  every K from 4 to 8: at K = 6, variance explained rises to 22.4% (22.9% on the players
  kept, 14.0% on those left out, who had 14.7% before), every archetype leads for 10-22% of
  players, and the largest score correlation between two archetypes falls from 0.63 to
  0.31. Leaving out 5% gave about the same (22.1%).

- **Significance:** paired bootstrap or Wilcoxon on `per_user/final_<variant>_s<seed>.parquet`
  (rows match by `user_index` within a seed).
- **Source:** `results/ablations/final/` (`summary.csv`, `seeds.csv`, `history/`,
  `per_user/`).


### 2.11 Diversity re-ranking (full data, served model)

**Takeaway.** Accuracy and catalogue coverage are not a strict trade-off at the top of the
list: re-ranking each player's top 100 with MMR over the model's game vectors at diversity
0.3 raises coverage from 36% to 43% at no measurable cost in nDCG@20. Past 0.5 accuracy
falls fast. Re-ranking by tag similarity adds visible genre variety but reaches fewer games
and leaves popularity bias almost unchanged.

| Similarity, diversity | nDCG@20 change (95% CI) | Coverage@20 | Top 20 among the 100 most popular | Tag distance |
|---|---|---|---|---|
| none | 0.3295 | 36.2% | 82.1% | 0.752 |
| vectors, 0.3 | +0.0002 (−0.0001 to +0.0005) | 43.2% | 78.9% | 0.758 |
| vectors, 0.5 | −0.0075 (−0.0081 to −0.0070) | 50.7% | 71.1% | 0.768 |
| vectors, 0.7 | −0.0668 (−0.0678 to −0.0658) | 57.4% | 49.0% | 0.785 |
| tags, 0.2 | +0.0001 (−0.0001 to +0.0004) | 37.9% | 82.3% | 0.764 |
| tags, 0.5 | −0.0080 (−0.0085 to −0.0075) | 46.1% | 80.3% | 0.798 |
| tags, 0.7 | −0.0327 (−0.0334 to −0.0319) | 53.2% | 75.1% | 0.831 |

- **The setting is chosen on validation.** Vectors 0.3 is the largest weight whose
  validation change includes zero (+0.0003, −0.0001 to +0.0006); test agrees.
- **Recovers coverage lost to tuning.** Tuning for nDCG cut coverage from 53% to 36%
  (section 2.10); re-ranking wins back 7 points of it without giving back accuracy.
- **Tags measure what they optimize.** Tag distance is both the tag re-ranker's objective
  and the diversity metric, so its gain there is partly by construction. Coverage and the
  popular share are independent of both re-rankers.
- **Source:** `results/ablations/final/rerank/final_default_s0_{vectors,tags}.csv`
  (`python -m archetyperec rerank --run-dir <run> --similarity vectors|tags`).

### 2.12 Explanations: how much of a score the archetypes carry (full data, served model)

**Takeaway.** Each recommendation's score splits exactly into the average player, one term
per archetype and a remainder (Methods, "Explaining a recommendation"). Popularity carries
most of every score: the average player gives about three quarters of it. Of the part that is
personal, the archetypes carry a median of about 40%, and almost every recommendation has an
archetype it can be credited to. So the archetype labels the app shows explain a real share
of why a game was picked for this player rather than for everyone.

| Measure, top 10 of 2,000 random players (4 samples) | Value |
|---|---|
| Average player's share of the score, mean (median) | 0.74 (0.69) |
| Archetypes' share of the personal part, median (interquartile range) | 0.41 (0.05 to 0.73) |
| Median per sample | 0.40 to 0.42 |
| Recommendations with an archetype that adds to the score | 99% |

- **The spread is wide.** For a quarter of recommendations the archetypes explain under 5% of
  the personal part, and for another quarter over 73%: some picks come from a player's
  archetype mix, others from taste the six archetypes don't capture.
- **The mean of the archetype share is not reported:** the personal part can be close to zero,
  which makes the ratio unstable. The median and quartiles are stable across samples.
- **Source:** `results/explanation_share.txt`
  (`python scripts/explanation_share.py > results/explanation_share.txt`).

## 3. References


- Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. Optuna: A next-generation
  hyperparameter optimization framework. KDD 2019.
- Carbonell, J., and Goldstein, J. The use of MMR, diversity-based reranking for reordering
  documents and producing summaries. SIGIR 1998.
- Cremonesi, P., Koren, Y., and Turrin, R. Performance of recommender algorithms on top-N
  recommendation tasks. RecSys 2010.
- Cutler, A., and Breiman, L. Archetypal analysis. Technometrics 36(4), 1994.
- Han, J., Pei, J., and Yin, Y. Mining frequent patterns without candidate generation. SIGMOD
  2000.
- He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., and Wang, M. LightGCN: Simplifying and
  powering graph convolution network for recommendation. SIGIR 2020.
- Krichene, W., and Rendle, S. On sampled metrics for item recommendation. KDD 2020.
- Rendle, S., Freudenthaler, C., Gantner, Z., and Schmidt-Thieme, L. BPR: Bayesian
  personalized ranking from implicit feedback. UAI 2009.
- Rong, Y., Huang, W., Xu, T., and Huang, J. DropEdge: Towards deep graph convolutional
  networks on node classification. ICLR 2020.
- Steck, H. Embarrassingly shallow autoencoders for sparse data. WWW 2019.
- Wang, X., He, X., Wang, M., Feng, F., and Chua, T.-S. Neural graph collaborative filtering.
  SIGIR 2019.
- Wu, J., Wang, X., Feng, F., He, X., Chen, L., Lian, J., and Xie, X. Self-supervised graph
  learning for recommendation. SIGIR 2021.
