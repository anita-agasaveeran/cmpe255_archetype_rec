# Design choices

Why the recommender is built the way it is. Each entry gives the decision, the
alternatives considered, the reasoning, and the evidence from this project's own experiments
(ablations and tuning) where there is some. This page is the source for the app's
design-choices page and answers the rubric's question about loss, activation, normalization,
augmentation and the other parameters.

**Where the numbers come from.** Unless stated otherwise they are from the 5,000-user dev
sample (`configs/dev.yaml`: 4,228 users and 1,639 games after cleaning), test nDCG@20 with
full-catalogue ranking, averaged over 3 seeds. "Δ" is the paired difference from the
reference model, computed seed by seed on identical splits (mean ± std over seeds). The
LightGCN ablations use the pre-tuning configuration (`default`: 3 layers, dim 64, lr 5e-3,
reg 1e-4), whose nDCG@20 is 0.318 ± 0.007. Full tables:
[README › Ablation study](../README.md#results-dev-sample-3-seeds),
[README › Hyperparameter tuning](../README.md#results-dev-sample),
[README › Association rules](../README.md#association-rules-archetyperecmodelsassocpy).
Reproduce with `python -m archetyperec ablate --spec configs/ablations.yaml` and
`python -m archetyperec tune --config configs/dev.yaml --model <name>`.

**Full-data confirmation.** The tuned settings were then checked on the full data
(56,391 users, 4,800 games; `configs/final.yaml`, 3 seeds): tuned LightGCN scores
0.330 ± 0.001 against 0.319 ± 0.001 before tuning (Δ +0.011 ± 0.001, the same gain as on
dev) and leads tuned item-kNN by +0.040 ± 0.001, at the cost of catalogue coverage (36%
against 53%). They are now the defaults in `configs/default.yaml`. Full table:
[README › Results](../README.md#full-dataset).

---

## Summary

| Choice | Decision | Strongest evidence |
|---|---|---|
| Model | LightGCN (graph propagation over the user-game graph) | 0 layers (plain MF): Δ −0.044; tuned LightGCN beats tuned item-kNN by +0.037 (full data: +0.040); EASE beats LightGCN by +0.024 but has no player vectors for archetypes |
| Loss | BPR (pairwise) | BCE: Δ −0.004 ± 0.002, worse on every seed |
| Activation | none | LeakyReLU: Δ +0.001 ± 0.001 (no gain), lower coverage |
| Per-layer weights | none | weight matrices: Δ −0.023 ± 0.007; with LeakyReLU (NGCF-style) −0.024 |
| Normalization | symmetric D^-1/2 A D^-1/2 | left D^-1 A: Δ −0.005 ± 0.001, but coverage 0.64 vs 0.53 |
| Layer combination | mean over layers 0..L | last layer only: Δ −0.032 ± 0.001, coverage 0.17 |
| Depth | 2-3 layers | 1 layer −0.011, 2 −0.004, 4 +0.002 at 68 epochs instead of 41 |
| Regularization | L2 on the batch's layer-0 embeddings, tuned to 3.6e-3 | most important parameter (fANOVA 0.41); reg 1e-3: Δ +0.008 ± 0.002; on the full data the tuned model trains to epoch 73 instead of overfitting after 28 |
| Optimizer, learning rate | Adam, tuned to 7.9e-3 | second most important parameter (fANOVA 0.25) |
| Embedding size | 128 after tuning (64 before) | dim 32 −0.005, dim 128 +0.002; fANOVA 0.02 |
| Initialization | normal, σ = 0.1 | not ablated (standard LightGCN practice) |
| Early stopping | on validation nDCG@20, every 5 epochs, patience 3 | the pre-tuning model peaks at epoch 25-30 on the full data and then overfits |
| Augmentation | edge dropout 0.15 (tuned); uniform negatives | edge dropout alone: Δ ±0.001; popularity negatives: Δ −0.041 |
| Positive threshold | at least 30 minutes played | trade-off between noisy positives and data size (see below) |
| Split and evaluation | random 70/10/20 per user; full-catalogue ranking | no timestamps in the data; sampled metrics are unreliable |
| Archetypes | archetypal analysis on centred user vectors, most distinctive 1% left out of the fit | centring leaves the fit unchanged and makes archetypes distinct (score correlation 0.05 vs 0.54); leaving out 1% stops a few extreme players claiming archetypes (K = 6: 22.4% of variance vs 15.7%) |
| New users | BPR fold-in with a pull toward the mean vector | from 3 games: 0.278 vs popularity 0.254; without the pull, below popularity |
| Rule baseline | FP-Growth rules, one game ⇒ one game, max confidence | two-game rules Δ −0.005; ties item-kNN |
| Diversity re-ranking | MMR over the model's game vectors, diversity 0.3 (evaluated, not served) | coverage 36% to 43% at +0.0002 nDCG@20 (−0.0001 to +0.0005); tag similarity at the same cost covers less (38%) |

---

## Model: LightGCN

**Decision.** LightGCN (He et al., SIGIR 2020): user and game embeddings are smoothed over
the user-game ownership graph, `E^(l+1) = Â E^(l)`, and the final embedding is the mean of
layers 0..L. The score of a game for a user is the dot product of their final embeddings.

**Alternatives.** Popularity; item-kNN on co-ownership; PureSVD (truncated SVD of the
interaction matrix); EASE (closed-form item-item weights); association rules (FP-Growth); plain matrix factorization with BPR
(LightGCN with 0 layers); NGCF-style graph convolution (weight matrices and non-linearities,
see below).

**Why.** The data is implicit feedback (owned and played, or not) on a sparse bipartite
graph (density 0.83%). Propagation lets a user's vector draw on games owned by similar
players several hops away, which matters most for the many users with small libraries.
The model stays linear, so a user vector can be rebuilt as a mix of archetype vectors, which
is what the archetype explanations and remixes need.

**Evidence.** Turning propagation off (0 layers, i.e. matrix factorization with BPR) costs
0.044 nDCG@20 and lowers coverage from 0.53 to 0.37. After tuning every model on validation,
LightGCN leads the best baseline by +0.037 (0.329 vs item-kNN 0.292; 95% bootstrap interval
of the per-user paired difference on seed 0: +0.035 to +0.042). PureSVD (0.275), association
rules (0.292) and popularity (0.255) trail.

**EASE is more accurate, and why LightGCN is still the model.** EASE (Steck, WWW 2019),
added late, learns a game x game weight matrix in closed form (one inverse of a 4,800 x 4,800
matrix, about a second). On the full data, with λ = 300 tuned on validation, it scores 0.354
against 0.330 for tuned LightGCN: +0.024 in every seed (seed 0 paired 95% interval +0.022 to
+0.024) and in every library-size group, though with lower coverage (27% vs 36%). So
LightGCN is not chosen for accuracy. It is chosen because the product needs a vector per
player: archetypes are found among player vectors, a player's weights and remixes rebuild
that vector, and a new visitor is folded in as a vector. EASE scores a library through the
game x game matrix and has no player vector to decompose. EASE is also the weaker choice
for the app's "build my library" visitors: on the 5,639 cold-start players it beats BPR
fold-in only from a full library (+0.014) and loses from 10, 5 and 3 games (−0.013, −0.044,
−0.072; from 3 games it is below popularity). A hybrid that ranks with EASE and explains with
LightGCN would therefore have to switch models at around 10-13 games, so it was not built.

## Loss: BPR

**Decision.** Bayesian Personalized Ranking: for an owned game i and a sampled non-owned game
j, minimize `-log σ(e_u·e_i − e_u·e_j)`.

**Alternatives.** Pointwise binary cross-entropy on the same triples:
`-log σ(e_u·e_i) − log(1 − σ(e_u·e_j))` (`model.loss: bce`).

**Why.** Only positives are observed. A non-owned game is not a known negative (the player
may simply not have found it), so a pairwise objective that only asks owned games to rank
above unowned ones matches the data and the top-K ranking task better than predicting
absolute labels.

**Evidence.** BCE: Δ −0.004 ± 0.002, worse on every seed; it also converges more slowly
(best epoch 63 vs 41) and covers fewer games (0.45 vs 0.53).

## Activation functions and per-layer weights: none

**Decision.** No non-linearity and no weight matrix in the propagation layers.

**Alternatives.** A learned dim × dim matrix per layer as in GCN/NGCF
(`model.layer_transform: true`), LeakyReLU after each layer (`model.activation:
leaky_relu`), or both (NGCF-style).

**Why.** The only input features are ID embeddings, which are themselves free parameters.
A weight matrix applied to them adds parameters but no information, and a non-linearity
adds training difficulty. LightGCN's paper argues this; here it was measured.

**Evidence.** Weight matrices: Δ −0.023 ± 0.007, worse on every seed, and they stop improving
earlier (best epoch 29). With LeakyReLU added (NGCF-style): −0.024 ± 0.008. LeakyReLU alone:
+0.001 ± 0.001, i.e. no gain, with lower coverage (0.47 vs 0.53). Leaving both out costs
nothing and keeps the model linear.

## Normalization: symmetric

**Decision.** `Â = D^-1/2 A D^-1/2`.

**Alternatives.** Left (random-walk) normalization `D^-1 A`, where each node takes the plain
average of its neighbours (`model.norm: left`).

**Why.** Symmetric normalization divides each message by the degrees of both ends, so a
popular game's influence on any single neighbour is damped, but its propagated vector is a
sum over many owners divided by √degree and grows with popularity.

**Evidence.** Left normalization: Δ −0.005 ± 0.001 (worse on every seed), but it covers far
more of the catalogue (0.64 vs 0.53). Popularity is predictive on this data, so the symmetric
form wins on accuracy; left normalization would be the choice if catalogue coverage mattered
more than nDCG.

## Layer combination: mean over layers

**Decision.** The final embedding is the mean of `E^(0)..E^(L)`.

**Alternatives.** The last layer only (`model.layer_combine: last`).

**Why.** Repeated smoothing pulls all embeddings toward the dominant (popular) directions of
the graph (over-smoothing). Keeping layer 0 in the mean preserves each user's and game's own
signal, and the intermediate layers add neighbourhoods of growing size.

**Evidence.** Last layer only: Δ −0.032 ± 0.001, and coverage collapses to 0.17: the lists
converge on the same popular games. (Its best epoch, 79 of 80, shows it also trains more
slowly, so part of the gap is speed; the coverage is the over-smoothing.)

## Depth (number of layers)

**Decision.** 3 layers before tuning; 2 after tuning (with stronger regularization).

**Evidence.** Relative to 3 layers: 1 layer −0.011, 2 layers −0.004, 4 layers +0.002 but 68
epochs instead of 41. Each extra hop helps less than the previous one. In tuning, `layers`
ranked third in importance (fANOVA 0.19), and all five best trials used 2 layers.

## Regularization

**Decision.** L2 penalty on the layer-0 embeddings of the users and games in each batch,
`reg · (‖e_u‖² + ‖e_i‖² + ‖e_j‖²) / (2 · batch)`, tuned to `reg` = 3.6e-3 (previously 1e-4).
Only the parameters actually used in a batch are penalized, as in LightGCN.

**Why.** On the full data the untuned model overfitted: validation nDCG@20 peaked at epoch 25
and then fell while the training loss kept falling. With the tuned penalty (36 times
stronger) it keeps improving until epoch 73 on average (65-85, 3 seeds) and scores +0.011
higher on test.

**Evidence.** In the ablations, reg 1e-3 was the only variant clearly better than the default
(Δ +0.008 ± 0.002, best on every seed) and was still improving at the 80-epoch cap; reg 1e-5
was worse (−0.004). Tuning confirmed it as the most important parameter (fANOVA importance
0.41), and the five best trials all used `reg` between 2.0e-3 and 3.9e-3.

## Optimizer and learning rate

**Decision.** Adam, learning rate tuned to 7.9e-3 (previously 5e-3), batch size 4096.

**Alternatives.** Learning rates from 1e-4 to 1e-2 (log scale) and batch sizes 1024-4096 in
the Optuna search.

**Evidence.** Learning rate was the second most important parameter (fANOVA 0.25); the five
best trials used 7.9e-3 to 9.5e-3. Before tuning, 5e-3 had already beaten 1e-3 clearly on the
dev sample (0.317 vs 0.278 at batch 2048). Batch size barely mattered (importance 0.01).
Adam itself was not ablated: it is the standard optimizer for embedding-based
recommenders and adapts per-parameter step sizes to the very uneven update frequency of
popular and rare games.

## Embedding size

**Decision.** 128 after tuning (64 before).

**Evidence.** dim 32: Δ −0.005; dim 128: Δ +0.002. Low importance in tuning (0.02), but the
best trials consistently picked 128. Training cost grows with the size, so 256 was not
worth it.

## Initialization

**Decision.** Embeddings drawn from a normal distribution with σ = 0.1.

**Evidence.** Not ablated. It is standard LightGCN practice; with Adam and early stopping the
scale of the initialization mainly affects the first few epochs.

## Early stopping and the selection metric

**Decision.** Evaluate on the validation split every 5 epochs (4 on dev), stop after 3
evaluations without improvement, and keep the best checkpoint. The selection metric is
validation nDCG@20; tuning selects on it too, and the test split is never used for any
choice.

**Why nDCG@20.** Users see a short ranked list. nDCG rewards hits near the top of the list
and handles users with different numbers of held-out games; recall@20 ignores the order
within the list. K = 20 matches a page of recommendations.

**Evidence.** On the full data the untuned model peaked at epoch 25-30 (3 seeds) and degraded
afterwards; early stopping kept the best epoch. The tuned model stops around epoch 90 with
its best at 65-85, so its 120-epoch cap is rarely reached (once in 6 full-data runs of the
tuned settings, the `outliers_off` variant).

## Augmentation

**Decision.** Edge dropout with p = 0.15 (tuned) as graph augmentation; uniform negative
sampling.

**Alternatives.** Image-style augmentation (crops, flips, noise) has no meaning for an
ownership graph, so the graph and the negatives are augmented instead:
- **Edge dropout** (DropEdge, the "ED" view of SGL; `model.edge_dropout`): each epoch the
  propagation graph keeps a random 1 − p of the training edges. Every owned game stays a
  training positive, so the model must also predict games whose edge it did not see.
- **Popularity-weighted negatives** (`model.neg_sampling: popularity`, p ∝ count^0.75): push
  popular games down harder to counter popularity bias.

**Evidence.** At the original regularization, edge dropout made no measurable difference
(0.1: Δ −0.000; 0.2: +0.001). In tuning it mattered alongside strong regularization: the
five best trials all used 0.15-0.25 (importance 0.12). Popularity negatives hurt badly
(Δ −0.041) and lowered coverage too: validation nDCG peaked at epoch 8, since on this data
popular games are often genuinely relevant and treating them as likely negatives fights
the signal.

## Positive threshold: 30 minutes of play

**Decision.** A game counts as a positive interaction once it has at least 30 minutes played.

**Alternatives.** Every owned game (0 minutes); a stricter 120 minutes.

**Why.** Steam libraries contain many games bought in bundles or sales and never played; they
say little about taste. A short threshold removes those without discarding real but brief
play.

**Evidence.** These variants change the positives, so their test sets differ and their
numbers are not directly comparable. Counting every owned game raised nDCG to 0.351 but
lowered recall to 0.364 (vs 0.389): users hold many more, easier test games, many of them
unplayed purchases. 120 minutes shrank the catalogue from 1,639 to 1,120 games. 30 minutes
keeps most of the catalogue while dropping unplayed games.

## Data split and evaluation protocol

**Decision.** For every user, a seeded random 70% / 10% / 20% of their games go to train /
validation / test (at least one training game each). Metrics rank every game the user has
not seen in training (full-catalogue ranking).

**Alternatives.** A temporal split (impossible: the data has no purchase or play dates);
leave-one-out; sampled-negative evaluation (rank the held-out game among 100 random ones).

**Why.** Sampled metrics can change the order of models and overstate quality (Krichene and
Rendle, KDD 2020), so every game is ranked. A per-user split keeps every user in all three
parts. Part A's split that holds out whole users (cold start, `split.cold_user_frac`) is
used only to evaluate new-user fold-in, since a held-out player has no learned vector.

**Multiple seeds.** Ablations and the final runs repeat every variant with 3 seeds, each seed
changing both the split and the model initialization, and compare variants seed by seed on
identical splits. Seed-to-seed spread (±0.007) is larger than many effects, but the paired
differences are tight (often ±0.001).

## Archetypes: archetypal analysis on centred vectors

**Decision.** Fit K archetypes (convex combinations of users) on the user vectors after
subtracting the average user vector, leaving the 1% of users furthest from the average out
of the fit; describe each by its top games and over-represented tags.

**Alternatives.** Uncentred vectors (`archetypes.center: false`); clustering such as
k-means (compared by Part C).

**Why archetypal analysis.** Archetypes are extreme, interpretable player types at the
corners of the data, and every user is a mix of them with weights that sum to 1, so a user
can be explained ("60% strategy, 30% shooter") and remixed (move the weights, recompute the
vector). Because scores are dot products, each recommendation's score also splits exactly
into the average player, one part per archetype and a remainder, so the app can say which
archetype a game comes from. On the served model the average player is about three quarters
of a score and the archetypes a median of about 40% of the rest (`results/explanation_share.txt`):
popular games carry most of every score, and the archetypes much of what is personal.

**Why centring.** Archetypal analysis is translation-equivariant: archetypes are convex
combinations of users and weights sum to 1, so shifting every vector shifts the archetypes
with it and leaves the weights, the fit and the remixes unchanged (variance explained 0.306
either way, 3 seeds). What changes is the description: uncentred, every archetype also
carries the average player, so their game scores correlate at 0.54 and their top lists
overlap; centred, the largest correlation is 0.05 and each archetype's top games are what
sets it apart.

**Leaving the most distinctive players out of the fit.** On the tuned full-data model,
K = 6 archetypes explained 15.7% of the variance (28.6% before tuning) and were unbalanced:
two broad archetypes led for 93% of players, three sharp niches (WWII tactics, VR, classic
shooters) for under 0.1% each. FurthestSum starts each archetype at an outermost point, and
a few dozen very distinctive players were enough to hold one at every K from 3 to 10.
`archetypes.trim: 0.01` leaves the 1% of players furthest from the average out of the fit;
they still get weights, and variance explained is measured on everyone. At K = 6 it explains
22.4% (22.9% on the players kept, 14.0% on those left out, against 14.7% before), every
archetype leads for 10-22% of players, and the largest score correlation between two
archetypes falls from 0.63 to 0.31. Leaving out 5% gave about the same (22.1%), so 1% is
the smaller change. K stays at 6; K = 7 adds an action-RPG/Dark Souls archetype if wanted.
(`artifacts/k_sweeps/`: untrimmed, trim 0.01 and 0.05, K 4-8.)

## New users: BPR fold-in

**Decision.** A visitor who lists a few games gets a vector built from those games' fixed
vectors: start from their mean, then 200 Adam steps of the model's BPR loss on the new
vector only, pulled toward the mean with strength `prior / n²` for n games.

**Alternatives.** The plain mean of the games' vectors; item-kNN on the listed games;
popularity.

**Evidence.** (Warm users re-folded, dev, test nDCG@20.) From 3 games: BPR 0.278, mean 0.277,
item-kNN 0.246, popularity 0.254. From 10 games: BPR 0.300 vs mean 0.281. From every training
game BPR matches the learned vectors (0.318 vs 0.317). Without the pull toward the mean,
BPR from 3 games overfits them and drops below popularity; `prior / n²` fades the pull as
more games are given.

On players the model never saw (full data, Part A's cold-start split, 5,639 players, half of
each library given and half ranked), BPR fold-in is best at every input size: from 3 games
0.384 vs item-kNN 0.371 and popularity 0.352; from all given games 0.427 vs 0.401 and 0.352.
BPR minus item-kNN, paired 95% CI: +0.013 (+0.010 to +0.015) from 3 games, +0.027 (+0.024 to
+0.029) from all.

**Settings for the tuned model.** The settings above were chosen on the pre-tuning dev
model. On the tuned model, re-folded training players reached only 0.306 against 0.330 for
their learned vectors, so the settings were tuned again (Optuna, 40 trials, validation games
of training players only): `steps` 400, `lr` 0.011, `reg` 0.026, `prior` 1.3 (was 200, 0.01,
0.03, 3). A weaker pull toward the mean is most of the gain (`prior` importance 0.72). On the
held-out players' test games, tuned minus old: +0.013 (+0.011 to +0.014) from all given games,
+0.007 (+0.005 to +0.008) from 10, no change from 3; re-folded training players now reach
0.325. `configs/default.yaml` uses the tuned values; the code defaults stay for dev.

## Association rules (frequent-pattern baseline)

**Decision.** FP-Growth over training libraries, rules with one game on each side, scored by
the maximum confidence of the rules a user's library satisfies (min support 0.005, min
confidence 0.1, chosen from a 96-setting validation grid). Optionally mined per archetype.

**Evidence.** Tuned rules tie with item-kNN (0.292 each): one-game rules scored by confidence
are a directional co-ownership similarity. Two-game antecedents: Δ −0.005, worse on every
seed. Per-archetype rules: Δ −0.014 but coverage 0.36 vs 0.09. Tuned LightGCN remains ahead
by +0.038 on average (seed 0, per-user paired 95% interval +0.036 to +0.044). Rules are kept as an explainable baseline: each
recommendation comes with the rule behind it.

## Diversity re-ranking: MMR over game vectors

**Decision.** Maximal marginal relevance over each player's top 100 games, with similarity
from the model's game vectors (cosine), at diversity 0.3: the largest weight whose
validation change in nDCG@20 includes zero.

**Why vectors over tags.** The plan proposed tag similarity, and both were run. They
diversify different things. Vector similarity says two games are alike when the same people
play them, so spreading a list across vectors spreads it across audiences and pushes out
the games everyone plays. Tag similarity spreads a list across genres, which a player can
see, but popular games span many genres, so popularity barely moves. The independent
measures favour vectors: at no measurable cost, vectors raise coverage from 36% to 43% and
cut the top-20 share of the 100 most popular games from 82% to 79%; tags (0.2) reach 38%
and 82%. At the same small cost (about −0.008), vectors cover 51% against 46%. Tags win only
on tag distance, the quantity they optimize (0.798 vs 0.768 at that cost). Vectors also need
no metadata. Their downside is that the variety is not one a player can name.

**Evidence.** Served model, test, paired per-player changes against no re-ranking: vectors
0.3 +0.0002 (−0.0001 to +0.0005), 0.5 −0.0075, 0.7 −0.067; tags 0.3 −0.0010, 0.5 −0.0080,
0.7 −0.033. Untuned LightGCN covered 53%, so re-ranking recovers part of the coverage that
tuning for nDCG cost, without giving back the accuracy.

---

## References

- X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, M. Wang. LightGCN: Simplifying and Powering Graph
  Convolution Network for Recommendation. SIGIR 2020.
- X. Wang, X. He, M. Wang, F. Feng, T.-S. Chua. Neural Graph Collaborative Filtering (NGCF).
  SIGIR 2019.
- S. Rendle, C. Freudenthaler, Z. Gantner, L. Schmidt-Thieme. BPR: Bayesian Personalized
  Ranking from Implicit Feedback. UAI 2009.
- J. Wu, X. Wang, F. Feng, X. He, L. Chen, J. Lian, X. Xie. Self-supervised Graph Learning for
  Recommendation (SGL). SIGIR 2021.
- Y. Rong, W. Huang, T. Xu, J. Huang. DropEdge: Towards Deep Graph Convolutional Networks on
  Node Classification. ICLR 2020.
- W. Krichene, S. Rendle. On Sampled Metrics for Item Recommendation. KDD 2020.
- P. Cremonesi, Y. Koren, R. Turrin. Performance of Recommender Algorithms on Top-N
  Recommendation Tasks (PureSVD). RecSys 2010.
- A. Cutler, L. Breiman. Archetypal Analysis. Technometrics 1994.
- J. Han, J. Pei, Y. Yin. Mining Frequent Patterns without Candidate Generation (FP-Growth).
  SIGMOD 2000.
- T. Akiba, S. Sano, T. Yanase, T. Ohta, M. Koyama. Optuna: A Next-generation Hyperparameter
  Optimization Framework. KDD 2019.
