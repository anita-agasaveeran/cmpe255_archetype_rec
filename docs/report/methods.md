# Methods (models, loss, augmentation, tuning)

*Part B's section of the report. Data preparation is described in the Data section (Part A)
and deployment in Part D's part of Methods. Numbers quoted here are from the dev sample; the
Experiments section gives the full results.*

## What existed before this project

The project extends a base repository shared with another course: the data pipeline (Steam
parsing, cleaning, per-user split), the popularity, item-kNN, PureSVD and LightGCN models, the
archetypal-analysis solver (from our CMPE 255 short-story repository) and the REST API. The
work described below is new for this project: per-user evaluation and the results layout, the
design-choice and augmentation options of LightGCN, the multi-seed ablation runner and study,
validation-only hyperparameter tuning, the EASE and association-rule recommenders (the
latter with per-archetype mining), recommendations for new users (fold-in), per-recommendation
explanations by archetype, and diversity re-ranking.

## Problem formulation

We observe implicit feedback: for each player u, the set of games they have played for at
least 30 minutes, written as a binary matrix R (users × games). A non-played game is
unknown, not negative. The task is top-K recommendation: for each player, rank every game
they have not interacted with in training so that their held-out games appear near the top.
Every model below produces a score s(u, i) for each player-game pair and is evaluated on the
same ranked lists.

## Baselines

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

## LightGCN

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

## Augmentation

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

## Hyperparameter tuning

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

## Experimental protocol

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

## Archetypes and explanations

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

## New players (fold-in)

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

## Diversity re-ranking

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

## References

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
