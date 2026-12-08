# Model card: ArchetypeRec (LightGCN + archetypal analysis)

## Model details

- **What it is.** A top-K game recommender for Steam players. LightGCN (a linear graph
  convolution over the user-game ownership graph, trained with the BPR ranking loss) learns a
  vector per player and per game; a game's score for a player is the dot product. Archetypal
  analysis on the player vectors finds K extreme player types ("archetypes"); every player is
  a weighted mix of them, which explains their recommendations and lets them be remixed.
- **Version.** Tuned configuration from the dev-sample study: dim 128, 2 layers, Adam with lr
  7.9e-3, L2 reg 3.6e-3, batch 4096, edge dropout 0.15, early stopping on validation nDCG@20
  (`configs/final.yaml`). The served run is `final_default_s0` once the full-data runs
  finish; until then `configs/default.yaml` (dim 64, 3 layers, lr 5e-3, reg 1e-4) is the
  trained full-data model.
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
| Known player (`GET /users/{id}/recommendations?k=10`) | Steam user ID from the training data | top-K unseen games with scores, titles and tags |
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

**Dev sample** (4,228 users, 1,639 games), tuned models, mean over 3 seeds (each seed a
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

**Full data** (pre-tuning configuration, one split, Colab T4): LightGCN nDCG@20 0.319, recall@20
0.385, coverage@20 48%; item-kNN 0.285; PureSVD 0.249; popularity 0.251. The tuned full-data
results with 3 seeds (`configs/final.yaml`, trained on an Apple M4 Pro GPU) will replace this
paragraph.

**New visitors** (dev, existing users re-folded from a subset of their games, test
nDCG@20): from 3 games 0.278 (popularity 0.254), from 10 games 0.300, from all their games
0.318 (the learned vectors: 0.317). This is optimistic, since the game vectors were trained
with these users' data; a held-out-user split (Part A) will give the true cold-start figure.

**Archetypes** (full data, K = 6): 28.6% of the variance of the centred player vectors; each
archetype leads for 7.7-22.6% of players.

## Known failure modes

- **Players with small libraries.** Quality rises with library size. Tuned LightGCN, dev, 3
  seeds, by number of known games:

  | Known games | Players (per seed) | nDCG@20 | No hit in the top 20 |
  |---|---|---|---|
  | ≤ 5 | 261 | 0.307 | 45% |
  | 6-10 | 714 | 0.293 | 39% |
  | 11-20 | 1,130 | 0.329 | 17% |
  | 21-50 | 1,454 | 0.336 | 5% |
  | > 50 | 669 | 0.360 | 1% |

  Light players also hold fewer test games, so a miss is likelier; LightGCN's lead over
  item-kNN shrinks from +0.052 (> 50 games) to +0.012 (≤ 5 games).
- **Popularity bias.** All models lean toward popular games, the baselines much more:
  popularity covers 3.5% of the catalogue in its top-20 lists on the dev sample (1.5% on the
  full data), PureSVD 8%, item-kNN 20%, LightGCN 47-53%. Tuning for nDCG lowered LightGCN's coverage (0.53 to 0.47), and symmetric
  normalization favours popular games (left normalization covers 0.64 at −0.005 nDCG).
- **Junk or mixed archetypes.** With K = 6 on the full data, one archetype is mostly
  little-played bundle games (weak tag lifts) and another is a mixed bag whose remixes are
  close to a third's; K = 6 is probably one too many. Archetype names are placeholders.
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
- **Tuned on a sample.** Hyperparameters were selected on the 5,000-user dev sample; the
  full-data confirmation (`configs/final.yaml`) is pending.

## Ethical considerations

- The data is public and pseudonymous; the app shows only game titles and aggregate archetype
  descriptions, never other players' libraries.
- Recommenders that favour popular games can make the popular more popular; coverage is
  reported next to accuracy for that reason, and remixing lets a player steer away from the
  default.
- Archetypes describe play patterns, not people; labels should stay descriptive of games
  ("strategy", "shooter"), not of the players.
