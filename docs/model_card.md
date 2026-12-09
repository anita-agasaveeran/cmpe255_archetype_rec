# Model card: ArchetypeRec (LightGCN + archetypal analysis)

## Model details

- **What it is.** A top-K game recommender for Steam players. LightGCN (a linear graph
  convolution over the user-game ownership graph, trained with the BPR ranking loss) learns a
  vector per player and per game; a game's score for a player is the dot product. Archetypal
  analysis on the player vectors finds K extreme player types ("archetypes"); every player is
  a weighted mix of them, which explains their recommendations and lets them be remixed.
- **Version.** Tuned configuration (selected on the dev sample, confirmed on the full data):
  dim 128, 2 layers, Adam with lr 7.9e-3, L2 reg 3.6e-3, batch 4096, edge dropout 0.15, up to
  120 epochs with early stopping on validation nDCG@20 (`configs/default.yaml`). The served
  run is `artifacts/ablations/final/final_default_s0` (full data, split seed 0, K = 6
  archetypes with `archetypes.trim: 0.01`, refitted without retraining), trained on an Apple M4 Pro GPU in 40 minutes.
- **Code.** `archetyperec/models/lightgcn.py`, `archetyperec/archetypes/`,
  `archetyperec/models/fold_in.py`. Design rationale: [design_choices.md](design_choices.md).
- **Baselines shipped alongside.** Popularity, item-kNN, PureSVD and association rules
  (FP-Growth), each tuned on validation.

## Intended use

- **Primary use.** Suggesting games a player is likely to play, from the games they already
  play, with an explanation in terms of player types; exploring "what would I be recommended
  if I were more of a strategy player?" by remixing archetype weights.
- **Users.** Course demo app visitors and the project team. Not a production store
  recommender.
- **Out of scope.** Decisions with consequences for a person (anything beyond suggesting
  games); players or games outside the training catalogue (new games cannot be recommended
  until retraining); predicting purchases or spending.

## Inputs and outputs

| Interface | Input | Output |
|---|---|---|
| Known player (`GET /users/{id}/recommendations?k=10`) | Steam user ID from the training data | top-K unseen games with scores, titles and tags; with `explain=true`, each score split into the average player, each archetype and the rest |
| New visitor (`ServingModel.recommend_for_items`, Part D's `POST /recommend`) | a list of game IDs they play (3 or more recommended) | top-K games, the visitor's archetype weights, a warning if fewer than 3 games |
| Archetypes (`GET /users/{id}/archetypes`) | user ID | weight per archetype (sums to 1) |
| Remix (`POST /users/{id}/remix`) | user ID and target archetype weights | re-ranked top-K games |
| Similar games (`GET /items/{id}/similar`) | game ID | most similar games by vector |

The model only uses which games a player has played for at least 30 minutes. It does not
use playtime amounts beyond that threshold, prices, reviews, or any demographic data.

## Training data

- **Source.** UCSD Steam dataset, Australian users (Kang and McAuley; Wan and McAuley; Pathak,
  Gupta and McAuley): user libraries with playtime, and game metadata. Public research data;
  user IDs are pseudonymous Steam IDs.
- **Processing.** Duplicates removed; 715 bot-like accounts (1%) removed with IsolationForest
  on behavioural features (unsupervised, no ground-truth labels); games without metadata
  dropped; a game is a positive once played 30 minutes; repeated 5/10 k-core.
- **Size after cleaning (full data).** 56,391 users, 4,800 games, 2,234,249 positive
  interactions (density 0.83%).
- **Split.** No timestamps exist, so each user's games are split at random: 70% train, 10%
  validation, 20% test (seeded). All selection (early stopping, tuning) uses validation only.

## Metrics

Ranking over the full catalogue (every game the player has not seen in training), so no
sampled negatives. Main metric nDCG@20; also recall@20 and catalogue coverage@20 (share of
games that appear in anyone's top 20).

**Full data** (56,391 players, 4,800 games; `configs/final.yaml`), mean over 3 seeds (each
seed a different split, all models sharing it) with the seed-to-seed std, and the 95%
bootstrap interval over players of the paired difference from tuned LightGCN on seed 0:

| Model | nDCG@20 (3 seeds) | Recall@20 | Coverage@20 | Paired Δ nDCG@20, seed 0 (95% CI) |
|---|---|---|---|---|
| **LightGCN (tuned)** | **0.330 ± 0.001** | **0.397** | 0.36 | |
| LightGCN (pre-tuning) | 0.319 ± 0.001 | 0.385 | 0.53 | −0.012 (−0.013 to −0.011) |
| EASE (tuned, not servable with archetypes) | 0.354 ± 0.001 | 0.422 | 0.27 | +0.023 (+0.022 to +0.024) |
| item-kNN (tuned) | 0.290 ± 0.001 | 0.348 | 0.19 | −0.040 (−0.042 to −0.039) |
| PureSVD (tuned) | 0.276 ± 0.001 | 0.335 | 0.03 | −0.054 (−0.056 to −0.053) |
| popularity | 0.250 ± 0.001 | 0.301 | 0.01 | −0.080 (−0.081 to −0.078) |

The differences hold in every seed. Seed 0's own interval for tuned LightGCN's nDCG@20 is
0.328-0.332. **EASE, a closed-form item-item model, is more accurate than the served
model** (+0.024 over 3 seeds, every library-size group) but has no player vectors, so it
cannot give archetype weights, remixes or vector-based fold-in; it is reported as the
strongest baseline, not served. For new visitors it is worse than BPR fold-in unless they
give a full library (from 3 games 0.311 vs 0.384, below popularity).

**Dev sample** (4,228 users, 1,639 games; used for tuning), tuned models, mean over 3 seeds (each seed a
different split), with the seed-to-seed std and a 95% bootstrap confidence interval over
users for seed 0:

| Model | nDCG@20 (3 seeds) | 95% CI, seed 0 | Recall@20 | Coverage@20 |
|---|---|---|---|---|
| **LightGCN (tuned)** | **0.329 ± 0.006** | 0.328-0.343 | **0.401** | 0.47 |
| LightGCN (pre-tuning) | 0.318 ± 0.007 | 0.319-0.333 | 0.389 | 0.53 |
| item-kNN (tuned) | 0.292 ± 0.005 | 0.290-0.305 | 0.354 | 0.20 |
| association rules (tuned) | 0.292 ± 0.004 | 0.289-0.303 | 0.355 | 0.09 |
| PureSVD (tuned) | 0.275 ± 0.004 | 0.272-0.287 | 0.340 | 0.08 |
| popularity | 0.255 ± 0.005 | 0.253-0.267 | 0.309 | 0.04 |

Paired per-user differences on seed 0 (95% bootstrap interval): tuned LightGCN minus item-kNN
+0.038 (+0.035 to +0.042); minus popularity +0.076 (+0.071 to +0.081); minus pre-tuning
LightGCN +0.010 (+0.007 to +0.013).


**New visitors** (full data, Part A's cold-start split: 5,639 players, 10%, left out of
training; each gives half their games and the other half is ranked; test nDCG@20): from 3
games 0.384 (popularity 0.352, item-kNN 0.371), from 10 games 0.407, from all given games
0.427 (item-kNN 0.401). BPR fold-in minus item-kNN, paired 95% CI: +0.013 (+0.010 to +0.015)
from 3 games, +0.027 (+0.024 to +0.029) from all. These values are higher than the warm
test numbers above only because half of each library is hidden; compare methods, not tables.
The fold-in settings (`steps` 400, `lr` 0.011, `reg` 0.026, `prior` 1.3) were tuned on
validation games for the tuned model; the earlier ones, chosen on the pre-tuning dev model,
scored 0.013 lower from a full library. Re-folding training players from all their games
gives 0.325 against 0.330 for their learned vectors.

**Archetypes** (served run, K = 6, the 1% most distinctive players left out of the fit):
22.4% of the variance of the centred player vectors. Each archetype leads for 10-22% of
players: 2D indie (Super Meat Boy, FEZ), free-to-play MMO/PvP (Trove, Unturned), casual and
hidden-object games, third-person shooters (Tomb Raider, Max Payne 3), simulation and
sandbox (Kerbal Space Program, Cities: Skylines) and Warhammer/fantasy strategy (XCOM, Dawn
of War II). Without leaving anyone out, the same model gave 15.7%, two archetypes leading
for 93% of players and three niches (WWII tactics, VR, classic shooters) leading for under
0.1% each. The pre-tuning model's six archetypes each led for 8-23% of players (28.6% of
variance).

## Known failure modes

- **Players with small libraries.** Quality rises with library size. Tuned LightGCN, full
  data, 3 seeds, by number of known (training) games:

  | Known games | Players (per seed) | nDCG@20 | No hit in the top 20 | Lead over item-kNN |
  |---|---|---|---|---|
  | ≤ 5 | 3,608 | 0.286 | 49% | +0.002 |
  | 6-10 | 9,126 | 0.301 | 38% | +0.025 |
  | 11-20 | 14,418 | 0.329 | 17% | +0.038 |
  | 21-50 | 19,200 | 0.340 | 5% | +0.046 |
  | > 50 | 10,039 | 0.355 | 1% | +0.057 |

  Light players also hold fewer test games, so a miss is likelier. For players with 5 or
  fewer known games, LightGCN is no better than item-kNN. Overall, 15% of players get no
  test game in their top 20.
- **Popularity bias.** All models lean toward popular games, the baselines much more. On
  the full data, popularity covers 1.4% of the catalogue in its top-20 lists, PureSVD 3%,
  item-kNN 19% and tuned LightGCN 36%. Tuning for nDCG cost LightGCN a third of its
  coverage (53% to 36%; on the dev sample 53% to 47%), so the accuracy gain partly comes
  from recommending a narrower set of games. Symmetric normalization also favours popular
  games (on dev, left normalization covers 0.64 at −0.005 nDCG). MMR re-ranking over the
  model's game vectors (diversity 0.3) wins back part of it at no measurable accuracy cost:
  coverage 36% to 43%, top-20 share of the 100 most popular games 82% to 79% (nDCG@20
  +0.0002, −0.0001 to +0.0005). It is evaluated, not yet applied by the API.
- **Weak or extreme archetypes.** The casual/hidden-object archetype's top games are
  little-played free-to-play and bundle titles, likely players with few real games. The 1%
  of players left out of the fit (the most distinctive ones) still get weights, but their
  vectors are explained less well (14.0% of variance vs 22.9% for everyone else).
  Archetype names are placeholders.
- **New games.** A game with no training interactions has no vector and is never
  recommended until the model is retrained.

## Limitations

- **No timestamps**, so the split is random rather than temporal: the test set contains games
  a player owned at the same time as their training games, which is easier than predicting
  the next game. Results may be optimistic relative to real future use.
- **Implicit, binary feedback.** Playtime above 30 minutes is treated as a positive and
  everything else as unknown; unplayed bundle games and gifts blur the signal.
- **One regional snapshot.** Australian users at the time of collection; tastes and the
  catalogue have moved on since.
- **Unsupervised cleaning.** The outlier removal has no ground-truth bot labels; some
  genuine heavy players may be dropped.
- **Tuned on a sample.** Hyperparameters were selected on the 5,000-user dev sample and then
  confirmed on the full data (same gains, 3 seeds), but not re-tuned there; a full-data
  search might find a better setting. The tuning pruner favoured fast-learning settings.

## Ethical considerations

- The data is public and pseudonymous; the app shows only game titles and aggregate archetype
  descriptions, never other players' libraries.
- Recommenders that favour popular games can make the popular more popular; coverage is
  reported next to accuracy for that reason, remixing lets a player steer away from the
  default, and diversity re-ranking widens what is shown at no accuracy cost.
- Archetypes describe play patterns, not people; labels should stay descriptive of games
  ("strategy", "shooter"), not of the players.
