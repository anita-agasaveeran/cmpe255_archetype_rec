# ArchetypeRec

Steam game recommendations explained by **player archetypes**.

A graph neural network (LightGCN) learns a vector for every player and every game.
**Archetypal analysis** then finds a few extreme, "pure" player types at the edges of
the player vectors and describes every player as a mix of them, for example 60%
archetype 2 and 30% archetype 5. Each archetype can be read off directly as the games
a pure member would play and the tags those games share. Changing a player's mix
re-ranks their recommendations.

This repository is the **shared base**: data pipeline, models, evaluation, archetypes
and a REST API. Course-specific work (reports, dashboards, cloud pipelines, agents,
UI) is built on top of it in separate repositories.

## Quick start

Requires Python 3.10+ (tested on 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Run commands from the repository root as `python -m archetyperec ...`. (On macOS,
folders synced by iCloud or similar can mark the virtual environment's `.pth` files as
hidden, and Python 3.12+ then skips them, so the `archetyperec` shortcut and imports
from other folders stop working. `python -m` from the repository root is not affected.
To restore the shortcut: `chflags nohidden .venv/lib/python3.*/site-packages/*.pth`.)

Smoke test on generated data (no download, under a minute):

```bash
python -m archetyperec prepare --config configs/synthetic.yaml --synthetic
python -m archetyperec compare --config configs/synthetic.yaml
python -m archetyperec serve --run-dir artifacts/synthetic_lightgcn
```

Real data (the two Steam files are about 77 MB together):

```bash
python -m archetyperec download
python -m archetyperec prepare
python -m archetyperec train                       # LightGCN with configs/default.yaml
python -m archetyperec compare                     # popularity, item-kNN, SVD, LightGCN on the same split
python -m archetyperec archetypes --run-dir artifacts/lightgcn_default --k 4 5 6 7 8   # other archetype counts, no retraining
python -m archetyperec fold-in --run-dir artifacts/lightgcn_default   # how well new users are served
python -m archetyperec ablate --spec configs/ablations.yaml           # ablation study, 3 seeds per variant
python -m archetyperec serve --run-dir artifacts/lightgcn_default
```

Use `--config configs/dev.yaml` for a 5,000-user development run. Change any setting
without editing a file: `python -m archetyperec train --set model.dim=128 archetypes.k=8`.
Training curves go to `runs/`: `tensorboard --logdir runs`.

Run the tests with `pytest`.

### Training on a GPU (Colab)

[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) runs the full dataset on
a Colab T4. It saves data, runs and TensorBoard logs to Google Drive, times five epochs
before the full run, then shows the comparison table, the archetypes and a remix
example. Training runs as a background process that logs to Drive, so a dropped
browser connection does not stop it: reconnect and rerun the cell to pick up the log.
Open it in Colab with File → Open notebook → GitHub. While this repository is
private, add a read-only GitHub token as the Colab secret `GITHUB_TOKEN`; the notebook
explains how.

## Data

The **UCSD Steam dataset** (Australian users), from Julian McAuley's lab:
[dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data).

| File | Contents |
|---|---|
| `australian_users_items.json.gz` | about 88k user libraries: every owned game with total and recent playtime |
| `steam_games.json.gz` | about 32k games: title, genres, tags, developer, price, release date |

Cite: W. Kang and J. McAuley, "Self-attentive sequential recommendation," ICDM 2018;
M. Wan and J. McAuley, "Item recommendation on monotonic behavior chains," RecSys 2018;
A. Pathak, K. Gupta and J. McAuley, "Generating and personalizing bundle recommendations on Steam," SIGIR 2017.

### Cleaning (`archetyperec/data/clean.py`)

Each step's user, game and interaction counts are written to `data/processed/data_report.json`.

1. Drop duplicate (user, game) rows.
2. **Remove bot-like accounts.** IsolationForest on per-user behaviour (library size,
   total and median playtime, share of games under an hour, recent activity, how
   concentrated playtime is), plus a hard cap on library size. Scores are saved to
   `user_outlier_scores.parquet`. There are no ground-truth bot labels, so this step is unsupervised.
3. Drop games with no metadata, so every recommendation can be explained.
4. A game counts as a **positive interaction** once it has at least 30 minutes played.
5. Repeated k-core filter: every user has at least 5 games and every game at least 10 users.

### Split (`archetyperec/data/split.py`)

The library data has no purchase dates, so a time-based split is not possible. Each
user's games are split at random with a fixed seed: 70% train, 10% validation, 20%
test, with at least one training game per user. The same seed gives the same split
everywhere.

## Models (`archetyperec/models/`)

| Model | Idea | Role |
|---|---|---|
| `popularity` | most-owned games for everyone | floor every model must beat |
| `itemknn` | cosine similarity of co-ownership, top 100 neighbours per game | association-style baseline |
| `svd` | PureSVD: truncated SVD of the user x game matrix | matrix-factorization baseline |
| `lightgcn` | LightGCN graph convolution, BPR loss, early stopping on validation nDCG@20 | main model |

Only `svd` and `lightgcn` produce user and game vectors, so only they are served and
explained with archetypes.

### Augmentation (LightGCN, both off by default)

Image-style augmentation (crops, flips, noise) has no meaning for an ownership graph, so
LightGCN augments the graph and the sampled negatives instead:

- `model.edge_dropout: p` (DropEdge, the "ED" view of SGL): each epoch the propagation
  graph keeps a random `1 - p` of the training edges and is renormalised. Every owned game
  is still a training positive, so the model also has to predict games whose edge it did not
  see. Validation, test and the saved vectors use the full graph.
- `model.neg_sampling: popularity` with `model.neg_alpha: 0.75`: the negative game is drawn
  with probability proportional to `count^alpha` (as in word2vec) instead of uniformly,
  which pushes popular games down harder.

With both off, training gives exactly the same vectors as before they existed. Their
effect is measured in the ablation study below.

## Evaluation (`archetyperec/eval/metrics.py`)

Every game a user has not seen in training is ranked (full-catalogue ranking, no
sampled negatives). Reported for each K: recall, precision, hit rate, nDCG, catalogue
coverage, plus MRR.

## Archetypes (`archetyperec/archetypes/`)

`aa.py` is the archetypal-analysis solver from the CMPE 255 short story
([repository](https://github.com/anita-agasaveeran/Assignment5)): alternating FISTA projected
gradient steps, FurthestSum / AA++ initialisation. `profile.py`:

- subtracts the average user vector first. Without this, the shared "mainstream"
  direction dominates: one archetype led for 96% of dev-sample users and the fit
  explained 16% of the variance, against 14–26% per archetype and 31% centred
  (`archetypes.center: false` turns it off for an ablation);
- fits K archetypes on up to 20,000 user vectors (3 restarts, best fit kept, up to
  1,000 iterations with early stopping; 100 iterations was not enough), then computes
  weights for every user;
- describes each archetype by its top games (highest `a_k · v_i`) and its
  over-represented tags (tag share among its top 100 games divided by catalogue share);
- **remixes** a user: moving the weights from `s` to `w` moves the user vector by
  `(w - s) @ A`, so unchanged weights return exactly the original recommendations.

### Choosing K without retraining

Archetypes only need the saved vectors, so

```bash
python -m archetyperec archetypes --run-dir <run> --k 4 5 6 7 8
```

refits them for each K (CPU only: about 30 s per K on the dev sample, expect a few
minutes per K on the full data). It prints every K's archetypes and writes
`archetype_sweep/k<K>.npz|json` and `archetype_sweep/summary.csv` in the run folder; the
run itself is unchanged. Variance explained always rises with K, so the summary also
reports how distinct and how real the archetypes are:

| Column | Meaning |
|---|---|
| `min_share`, `max_share` | share of users led by the smallest / largest archetype |
| `max_score_corr` | highest correlation between two archetypes' game scores (`closest_pair` names them) |
| `max_top_overlap` | highest share of top-15 games two archetypes have in common |

Add `--save` with a single K to make that fit the run's archetypes (the API then serves it);
the archetypes it replaces are kept in `archetype_sweep/backup_k<K>.*`. Settings come from
the run's `config.yaml`, and `--set archetypes.n_iter=1000 ...` changes them (other sections
cannot change without retraining).

### New users ("fold-in", `archetyperec/models/fold_in.py`)

A visitor who is not in the training data lists a few games they play, and gets a vector
built from those games' (fixed) vectors, so they get recommendations, archetype weights
and remixes like any training user. NumPy only; one visitor takes a few milliseconds.

- `mean`: the average of the chosen games' vectors.
- `bpr` (default): starts from `mean` and runs 200 Adam steps of the model's own BPR loss
  on the new vector only, with a pull back toward `mean` of strength `prior / n²` for `n`
  games. Without that pull, BPR from 3 games overfits them and ranks below popularity.

Settings live in the `fold_in` config section. `ServingModel` exposes it as
`recommend_for_items(item_ids, k, method)` and `remix_for_items(item_ids, weights, k, method)`,
which return `items` (as `recommend`, never one of the given games), `archetypes` (the
visitor's weights, as `user_archetypes`), `n_input` (distinct games used) and `warning`
(set when fewer than `fold_in.min_items` = 3 games were given). Duplicates are ignored, an
empty list raises `ValueError`, and unknown IDs raise `UnknownItemsError` (a `KeyError`
whose `item_ids` lists all of them).

`python -m archetyperec fold-in --run-dir <run>` measures it. Until a split with whole
users held out exists, it ignores every user's learned vector, rebuilds it from (a random 3,
5, 10 or all of) their training games, and ranks their test games as in `train`. This is
optimistic, since the item vectors were trained on these users' games. It compares
`learned` (the run's own vectors), `popularity`, `itemknn` (scored from the same games),
`mean` and `bpr`, and for folded-in vectors reports how far their archetype weights are from
the learned ones (`arch_tv`, total-variation distance) and how often the main archetype
matches (`arch_same_top`). Output: `<run>/fold_in.csv` and `results/fold_in/<run>.csv`.
Dev sample, test nDCG@20 (the item-vector run is `lightgcn` from the table below):

| Games given | popularity | item-kNN | mean | bpr | learned |
|---|---|---|---|---|---|
| 3 | 0.254 | 0.246 | 0.277 | **0.278** | |
| 5 | 0.254 | 0.266 | 0.280 | **0.288** | |
| 10 | 0.254 | 0.279 | 0.281 | **0.300** | |
| all (median 19) | 0.254 | 0.286 | 0.281 | **0.318** | 0.317 |

With every training game, `bpr` gives the same main archetype as the learned vector for
87% of users (`mean`: 76%); from 3 games, 55%.

Archetype names are placeholders (`Archetype 1` ...) until someone writes real ones.

On the synthetic data, where four archetypes are planted with two favourite genres
each, the fitted archetypes recover all four genre pairs.

## Results

### Full dataset

`configs/default.yaml`, trained on a Colab T4 with `notebooks/colab_train.ipynb`.

| Cleaning step | Users | Games | Interactions |
|---|---|---|---|
| raw | 70,912 | 10,978 | 5,153,209 |
| after removing 715 bot-like accounts (1%) | 70,197 | 10,768 | 5,056,780 |
| games with metadata (1,747 games without it, 17% of interactions) | 68,090 | 9,021 | 4,212,862 |
| at least 30 minutes played | 66,797 | 7,786 | 2,268,483 |
| k-core (5 games per user, 10 users per game) | **56,391** | **4,800** | **2,234,249** |

Density is 0.83%. Split: 1,611,806 train, 197,306 validation and 425,137 test interactions.

Test set, full-catalogue ranking:

| Model | Recall@20 | nDCG@20 | Recall@50 | nDCG@50 | Coverage@20 | Train time |
|---|---|---|---|---|---|---|
| popularity | 0.301 | 0.251 | 0.434 | 0.294 | 1.5% | 0 s |
| item-kNN | 0.339 | 0.285 | 0.476 | 0.330 | 18.4% | 0.9 s (CPU) |
| PureSVD (8 factors) | 0.315 | 0.249 | 0.465 | 0.298 | 4.7% | 0.6 s (CPU) |
| **LightGCN** | **0.385** | **0.319** | **0.539** | **0.370** | **48.4%** | 33 min (T4) |

- LightGCN's nDCG@20 is 12% above item-kNN and 27% above popularity, and its top-20
  lists use 48% of the catalogue against 1.5% for popularity.
- LightGCN took about 49 s per epoch. Validation nDCG@20 peaked at 0.231 at epoch 25,
  then fell while the training loss kept dropping (mild overfitting); early stopping
  ended training at epoch 40 and kept the epoch-25 model. A stronger `model.reg` is the
  first thing to try.
- PureSVD is no better than popularity here either (see the dev-sample notes).

Six archetypes (`archetypes.k: 6`) explain 28.6% of the variance of the centred user vectors:

| # | Leads for | Over-represented tags | Example top games |
|---|---|---|---|
| 1 | 19.9% | Rogue-lite, Rogue-like, Dungeon Crawler | Darkest Dungeon, Rogue Legacy, FTL: Faster Than Light |
| 2 | 16.8% | Military, War, World War II, RTS | Empire: Total War, Wargame: Airland Battle, Company of Heroes |
| 3 | 22.6% | Free to Play, Massively Multiplayer, Survival | BLOCKADE 3D, Unturned, Brick-Force |
| 4 | 7.7% | Touch-Friendly, 2D, Puzzle (weak lifts) | Anomaly: Warzone Earth, Really Big Sky, Dead Bits |
| 5 | 21.5% | MOBA, Massively Multiplayer, Free to Play (weak lifts) | S.K.I.L.L. - Special Force 2, Counter-Strike: Global Offensive, Soccer Manager |
| 6 | 11.5% | Third-Person Shooter, Stealth, Story Rich | DmC: Devil May Cry, Batman: Arkham Knight, Rise of the Tomb Raider |

Archetypes 1, 2, 3 and 6 are clear. Archetype 4 is mostly little-played bundle-style
games, and archetype 5 is a mixed bag whose remixed lists are close to archetype 3's, so
K = 6 is probably one too many; `python -m archetyperec archetypes --k 4 5 6 7 8` (notebook
cell 12) compares other values. Remix example: a player led 64% by archetype 3 gets
Company of Heroes, Chivalry: Medieval Warfare and Red Orchestra 2 when moved fully to
archetype 2, and Naruto Shippuden: Ultimate Ninja Storm 3, DmC and Saints Row IV when
moved to archetype 6.

### Dev sample

`configs/dev.yaml`: 5,000 sampled users, which leaves 4,228 users, 1,639 games and
157k interactions after cleaning. Used for tuning on a laptop CPU.

| Model | Recall@20 | nDCG@20 | Recall@50 | nDCG@50 | Train time (CPU) |
|---|---|---|---|---|---|
| popularity | 0.308 | 0.254 | 0.448 | 0.300 | 0 s |
| item-kNN | 0.349 | 0.286 | 0.494 | 0.333 | 0.1 s |
| PureSVD (8 factors) | 0.323 | 0.252 | 0.476 | 0.301 | 0.1 s |
| **LightGCN** | **0.390** | **0.317** | **0.551** | **0.369** | 45 s |

The results closely match the full data, so the sample is a fair stand-in for quick
experiments. Tuning notes: learning rate 0.005 beat 0.001 (nDCG@20 0.317 vs 0.278 at batch
2048); PureSVD is best with very few factors (nDCG@20 0.278 at 4, 0.160 at 32), because
this data is dominated by popular games. Its five archetypes (variance explained 0.31,
each leading for 14-26% of users) were free-to-play MMO/PvP, shooters, grand strategy and
war, 2D indie platformers, and fantasy RPGs.

## Ablation study (`archetyperec/ablate.py`)

```bash
python -m archetyperec ablate --spec configs/ablations.yaml              # every variant, 3 seeds
python -m archetyperec ablate --only default layers_0 --seeds 0          # a subset
python -m archetyperec ablate --dry-run                                  # list the runs only
```

The spec names a base config, the seeds, settings for every run, and the variants, each a
set of `--set`-style overrides. A seed sets both `model.seed` and `split.seed`, and every
variant with the same seed gets the same split, so each variant is compared with `default`
seed by seed (paired). Variants fall into three groups by the keys they change:

- **model**: trained on the base data, directly comparable with `default`;
- **data** (any `data.*` key): prepared once into their own `processed_dir`, then split per
  seed. These change the users, games or positives, so **the test set is not default's**;
  they are marked `same_test_set = False` (and `*` when printed) and their deltas are only
  indicative;
- **archetypes** (only `archetypes.*` keys): archetypes are refitted on the `default` run's
  vectors for the same seed, and only archetype numbers are reported.

Output goes to `results/ablations/<name>/`: `seeds.csv` (one row per variant and seed;
finished rows are skipped on a rerun, so an interrupted study resumes), `summary.csv` (per
variant: mean and std over seeds of every metric, and `delta_<metric>_mean`/`_std`, the
paired difference from `default`), plus the usual `runs.csv`, `per_user/` and `history/`.

## API (`archetyperec/serving/api.py`)

`python -m archetyperec serve --run-dir <run>` starts FastAPI on port 8000 (docs at `/docs`).

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | status and counts |
| GET | `/model` | run name, model and test metrics |
| GET | `/archetypes` | every archetype with top games and tags |
| GET | `/users/{user_id}/recommendations?k=10` | top unseen games |
| GET | `/users/{user_id}/archetypes` | the user's archetype weights |
| POST | `/users/{user_id}/remix` | re-ranked games for body `{"weights": [...], "k": 10}` |
| GET | `/items/{item_id}/similar?k=10` | most similar games by vector |

The server loads only NumPy files from the run folder, so it needs no GPU or PyTorch at inference time.

## Layout

```
archetyperec/
  config.py            all settings (dataclasses <-> YAML)
  cli.py               download | prepare | train | compare | archetypes | fold-in | ablate | serve
  pipeline.py          prepare -> train -> evaluate -> archetypes -> save
  ablate.py            ablation study: config variants x seeds, mean ± std and paired deltas
  data/                download, Steam parsing, cleaning, outliers, split, sparse matrices, synthetic data
  models/              popularity, item-kNN, PureSVD, LightGCN, new-user fold-in
  eval/metrics.py      ranking metrics
  archetypes/          AA solver and player profiles
  serving/             run artifacts and the REST API
configs/               default (full data), dev (5k users), synthetic (smoke test), ablations (study spec)
notebooks/             colab_train.ipynb: full-data GPU run on Colab
tests/                 pytest suite on synthetic data
```

Generated folders (`data/`, `artifacts/`, `runs/`) are git-ignored and rebuilt by the CLI.

## Run folder

`artifacts/<run_name>/` holds `config.yaml`, `metrics.json` (validation history, test
metrics, data report), `per_user_test.parquet`, `history.csv` (LightGCN only),
`embeddings.npz`, `ids.npz`, `seen.npz`, `archetypes.npz`, `archetypes.json` and
`items.parquet`. Popularity and item-kNN runs have no vectors, so their folders hold only
`metrics.json` and `per_user_test.parquet`.

## Results folder

Every `train` (and each model in `compare`) also writes to `results/` (`results_dir` in
the config), which collects all runs in one place for analysis and plotting:

| File | Contents |
|---|---|
| `runs.csv` | one row per run: run name, model, finish time, device, train seconds, epochs run, best epoch, every config setting as a dotted column (`model.dim`, `data.min_playtime_minutes`, ...), and every validation (`val_`) and test (`test_`) metric. Rerunning a run name replaces its row |
| `per_user/<run>.parquet` | test metrics for every evaluated user (see below) |
| `fold_in/<run>.csv` | written by `fold-in`: one row per input size and method, with the test metrics, `mean_input` (games given on average), `fold_in_seconds`, `arch_tv` and `arch_same_top` |
| `history/<run>.csv` | one row per epoch: `epoch`, `bpr_loss`, `seconds`, and `val_` metrics on evaluation epochs (LightGCN only) |

Per-user columns: `user_index`, `user_id`, `n_seen` (games already known: train +
validation), `n_heldout` (test games), `first_hit_rank` (1-based, 0 = no hit in the top
max(K)), `mrr`, `recall@K`, `precision@K`, `hit@K`, `ndcg@K` for each K, and `top_items`
(the top max(K) recommended item indices, best first; item index i is row i of the run's
`items.parquet`). Column means equal the aggregate test metrics, and runs on the same split
share user indices, so models can be compared user by user (paired bootstrap, Wilcoxon) and
split by user group (library size, dominant archetype).
