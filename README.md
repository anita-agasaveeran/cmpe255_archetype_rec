# ArchetypeRec

**Steam game recommendations explained by player archetypes.**

CMPE 255 Data Mining · San José State University · Fall 2026 · Team Hike the Model

A graph neural network (LightGCN) learns a vector for every player and every game.
**Archetypal analysis** then finds six extreme, "pure" player types at the edges of the
player vectors and describes every player as a mix of them. Each archetype reads off
directly as the games a pure member would play and the tags those games share, every
recommendation's score splits exactly into those archetypes, and changing a player's mix
re-ranks their list live.

Trained and evaluated on 56,391 Steam players and 4,800 games. The served model reaches
**0.3295 test nDCG@20**, ranking the full catalogue.

## Submission artifacts

| | |
|---|---|
| **Live demo** | https://archetyperec-site.amplify.app |
| **Video** | https://www.youtube.com/watch?v=D6LGNLyI74o |
| **Final report** (32 pp, all four parts) | [`docs/report/ArchetypeRec_Final_Report.pdf`](docs/report/ArchetypeRec_Final_Report.pdf) |
| **Slide deck** (18 slides, all four parts) | [`slides/ArchetypeRec_All_Slides.pdf`](slides/ArchetypeRec_All_Slides.pdf) · [`.pptx`](slides/ArchetypeRec_All_Slides.pptx) |
| **REST API** | https://otanf4opyfd5bzbnggvy4eoxg40vjfit.lambda-url.us-west-2.on.aws |

The demo needs no account: list a few games you play and the model places you among the
archetypes. It is a static React app on AWS Amplify calling a FastAPI service on AWS
Lambda. The function scales to zero, so the first request after an idle period takes ten
to twenty seconds while the container starts; the app shows a waking state while it does.
Routes are hash-based (`/#/metrics`), because this Amplify tier exposes no rewrite rules.

## Team and contributions

| Part | Member | Scope | Report section | Slides |
|---|---|---|---|---|
| A | Salih Eren Yüzbaşıoğlu | Data and methodology, CRISP-DM | [`part_a_intro_related_data.md`](docs/report/part_a_intro_related_data.md) | [`Part A Slides.pptx`](slides/) |
| B | Anita Agasaveeran | Modeling and experiments | [`part_b_report.md`](docs/report/part_b_report.md) | [`Part B Slides.pptx`](slides/) |
| C | Olivia Hunter | Evaluation, visualization, archetypes | [`experiments_and_results.md`](docs/experiments_and_results.md) | [`Part C Slides.pptx`](slides/) |
| D | Ameya Mathew | Deployment and MLOps | [`deployment_part_d.md`](docs/report/deployment_part_d.md) | [`Part D Slides.pptx`](slides/) |

## Deliverables map

| Required | Where |
|---|---|
| Demo video, 5–15 min | [YouTube](https://www.youtube.com/watch?v=D6LGNLyI74o) — purpose, ablations, tuning, deployment, CRISP-DM, live demo |
| Presentation deck | [`slides/ArchetypeRec_All_Slides.pptx`](slides/ArchetypeRec_All_Slides.pptx) |
| CRISP-DM artifacts | [`docs/crisp-dm/`](docs/crisp-dm/) — see Methodology below |
| Runnable app: retrain and infer | `make data train compare serve`, or `docker compose up` — see Quick start |
| Production inference website | https://archetyperec-site.amplify.app |
| Cloud deployment, with console evidence | [`docs/aws_deployment.md`](docs/aws_deployment.md) — what runs on AWS, and what did not |
| Cloud training/eval pipeline | [`cloud/pipeline.py`](cloud/pipeline.py) — SageMaker, five stages with a quality gate |
| Evaluation dashboards (TensorBoard) | [`results/tensorboard/screenshots/`](results/tensorboard/) |
| Model evaluation and metrics | [`results/`](results/) — 75 figures; report Parts B and C |
| Visualization of model metrics | [`results/model_comparison/`](results/), [`clustering/`](results/), [`dimensionality_reduction/`](results/), [`beyond_accuracy/`](results/), [`failure_cases/`](results/) |
| Why these loss functions, normalization, augmentation | [`docs/design_choices.md`](docs/design_choices.md), also rendered in the app under *How it works* |
| Inputs, outputs, key metrics | [Deployment section](#deployment-cloud-frontend) below, and report Part D |
| Source code | this repository |

## Methodology

The project follows **CRISP-DM**. All six phases are documented, one file per phase, in
[`docs/crisp-dm/`](docs/crisp-dm/), together with a table mapping CRISP-DM to KDD and
SEMMA and linking every team artifact to the phase it belongs to.

| Phase | Document | Owner |
|---|---|---|
| 1. Business understanding | [`01_business_understanding.md`](docs/crisp-dm/01_business_understanding.md) | Part A |
| 2. Data understanding | [`02_data_understanding.md`](docs/crisp-dm/02_data_understanding.md) | Part A |
| 3. Data preparation | [`03_data_preparation.md`](docs/crisp-dm/03_data_preparation.md) | Part A |
| 4. Modeling | [`04_modeling.md`](docs/crisp-dm/04_modeling.md) | Part B |
| 5. Evaluation | [`05_evaluation.md`](docs/crisp-dm/05_evaluation.md) | Part C |
| 6. Deployment | [`06_deployment.md`](docs/crisp-dm/06_deployment.md) | Part D |

## Where things are

| | |
|---|---|
| CRISP-DM, all six phases | [`docs/crisp-dm/`](docs/crisp-dm/) |
| Data card · model card · design choices | [`docs/data_card.md`](docs/data_card.md) · [`docs/model_card.md`](docs/model_card.md) · [`docs/design_choices.md`](docs/design_choices.md) |
| Archetype naming and evidence | [`docs/archetype_names.md`](docs/archetype_names.md) |
| Notebooks (EDA executed with outputs) | [`notebooks/`](notebooks/) |
| Models, evaluation, archetypes | [`archetyperec/`](archetyperec/) |
| Evaluation figures and tables | [`results/`](results/) |
| Web app (React) and REST API | [`frontend/`](frontend/) · [`archetyperec/serving/api.py`](archetyperec/serving/api.py) |
| Cloud pipeline, container, Lambda | [`cloud/`](cloud/) · [`docs/aws_deployment.md`](docs/aws_deployment.md) |
| Docker, Makefile, CI | [`Dockerfile`](Dockerfile) · [`Makefile`](Makefile) · [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

## Headline results

Full data, 56,391 players, 4,800 games, test nDCG@20, three seeds:

| Model | nDCG@20 | Coverage@20 |
|---|---:|---:|
| EASE | **0.3536** | 26.9% |
| LightGCN (tuned, served) | 0.3301 | 36.3% |
| LightGCN (pre-tuning) | 0.3192 | 52.6% |
| item-kNN (tuned) | 0.2904 | 18.7% |
| PureSVD (tuned) | 0.2760 | 2.9% |
| Popularity | 0.2503 | 1.4% |

EASE is the more accurate model. LightGCN is the one we serve, because EASE has no player
vectors — and without those there are no archetypes, no remixing and no fold-in for new
visitors. The 0.024 nDCG gap is the measurable price of a system that can explain itself.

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
python -m archetyperec train                       # tuned LightGCN, configs/default.yaml (GPU advised; --set model.device=mps on a Mac)
python -m archetyperec compare                     # popularity, item-kNN, SVD, LightGCN on the same split
python -m archetyperec archetypes --run-dir artifacts/lightgcn_default --k 4 5 6 7 8   # other archetype counts, no retraining
python -m archetyperec fold-in --run-dir artifacts/lightgcn_default   # how well new users are served
python -m archetyperec ablate --spec configs/ablations.yaml           # ablation study, 3 seeds per variant
python -m archetyperec tune --model lightgcn --trials 60              # Optuna, selected on validation
python -m archetyperec serve --run-dir artifacts/lightgcn_default
```

Use `--config configs/dev.yaml` for a 5,000-user development run. Change any setting
without editing a file: `python -m archetyperec train --set model.dim=128 archetypes.k=8`.
Training curves go to `runs/`: `tensorboard --logdir runs`.

Run the tests with `pytest`.

### Training on a GPU

**Apple-silicon Mac (used for the final runs).** PyTorch's MPS backend runs LightGCN on the
Mac's GPU. The final study ran on an M4 Pro: 27 s per full-data epoch with the tuned
settings. The graph propagation, the bulk of each step, is about 13 times slower on the
same Mac's CPU. `device: auto` picks CUDA or the CPU, never MPS, so ask for it explicitly:

```bash
caffeinate -i python -m archetyperec ablate --spec configs/final.yaml --seeds 0 --set model.device=mps
```

`caffeinate` keeps the Mac awake for the 2 hours 10 minutes a seed took; keep it plugged in.
Evaluation, archetype fitting and saving run on the CPU, as on Colab. MPS and CPU draw
different random numbers, so their runs are not bit-identical: on the dev sample, the same
split gave test nDCG@20 0.329 on MPS and 0.333 on the CPU, within the ±0.006 seed-to-seed
spread. Within a study every model of a seed runs on the same machine, so the paired
comparisons are unaffected.

**Colab.** [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) runs the same study
on a Colab T4, for when no local GPU is available; the free tier sometimes has no GPU to
assign. It saves data, runs and TensorBoard logs to Google Drive,
times five epochs of tuned LightGCN, runs `ablate --spec configs/final.yaml` (seed 0 of
everything first, then seeds 1 and 2), then shows the results table, the archetypes,
fold-in results and a remix example. Training runs as a background process that logs to Drive, so a dropped
browser connection does not stop it: reconnect and rerun the cell to pick up the log.
Open it in Colab with File → Open notebook → GitHub. Cell 3 checks out
`BRANCH` (`part-b/tuning` until Part B is merged, then `main`); push that branch first. While this repository is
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
| `ease` | EASE (Steck 2019): closed-form game x game weights that rebuild each library from its other games | strong item-item baseline |
| `lightgcn` | LightGCN graph convolution, BPR loss, early stopping on validation nDCG@20 | main model |
| `assoc` | association rules mined with FP-Growth, globally or per archetype | frequent-pattern baseline with built-in explanations |

Only `svd` and `lightgcn` produce user and game vectors, so only they are served and
explained with archetypes. `ease` scores a player directly from their library through a
game x game matrix, with no player vector.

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

### Design options (LightGCN, for ablations)

LightGCN is defined by what it leaves out of graph convolution. Each choice can be undone
on its own, so the ablation study measures it instead of citing it:

| Setting | Default (LightGCN) | Alternative |
|---|---|---|
| `model.loss` | `bpr`: pairwise, -log σ(e_u·e_i − e_u·e_j) | `bce`: pointwise, -log σ(e_u·e_i) − log(1 − σ(e_u·e_j)) on the same triples |
| `model.layer_transform` | `false` | `true`: a learned dim × dim matrix W_l per layer, as in NGCF/GCN (not regularised) |
| `model.activation` | `none` | `leaky_relu` (slope 0.2, as in NGCF) after each layer |
| `model.norm` | `symmetric`: D^-1/2 A D^-1/2 | `left`: D^-1 A, the plain average of a node's neighbours |
| `model.layer_combine` | `mean` over layers 0..L | `last`: layer L only |

With the defaults, training gives the same vectors as before these options existed.

### Association rules (`archetyperec/models/assoc.py`)

The frequent-pattern mining approach: each user's training library is a transaction, and
FP-Growth (mlxtend) mines the game sets owned by at least `assoc_min_support` of users (up to
`assoc_max_len` games). Every rule A ⇒ b with confidence ≥ `assoc_min_confidence` is kept:
support is the share of users owning A and b, confidence the share of A's owners who also own
b, lift the confidence over b's base rate. A game is scored by the rules whose left side the
user owns, by their maximum or sum (`assoc_agg`) of confidence or lift (`assoc_metric`);
games no rule reaches are ranked by popularity.

**Per-archetype rules** (`assoc_segment_run`): users are grouped by their dominant archetype
in a trained run (cluster, then mine within each segment), rules are mined in each group,
and each user is scored with their own group's rules. The run must use the same data and
split, or its archetypes would carry test games into the segments; `train` refuses a
mismatch. `{seed}` in the path is replaced by the seed, so ablation studies can point at the
LightGCN run of the same seed.

Every rule is saved as `rules.parquet` in the run folder, and `top_rule(user, game)` returns
the rule behind a recommendation, which is an explanation in itself:

| Recommended | Because the user owns | Confidence | Lift |
|---|---|---|---|
| Left 4 Dead 2 | Counter-Strike | 0.53 | 1.3 |
| PAYDAY 2 | The Ship: Murder Party | 0.52 | 1.9 |
| No More Room in Hell | Red Crucible: Firestorm | 0.45 | 3.4 |

Settings were tuned on validation (`tune --model assoc`, a grid of 96: support 0.005-0.05,
confidence 0.05-0.2, length 2 or 3, confidence or lift, sum or max). The best: support
0.005, confidence 0.1, length 2, confidence, max; below support 0.01 the gain was only
0.001. Then `configs/assoc.yaml` compared variants on test, 3 seeds on the same splits as the
LightGCN ablation (Δ against the tuned global rules, paired):

| Variant | nDCG@20 | Δ (paired) | Recall@20 | Coverage@20 |
|---|---|---|---|---|
| `default`: tuned global rules | 0.292 ± 0.004 | — | 0.355 | 0.093 |
| `len3`: also two games ⇒ one | 0.287 ± 0.004 | -0.005 ± 0.000 | 0.351 | 0.093 |
| `untuned`: support 0.02, length 3, sum | 0.273 ± 0.004 | -0.019 ± 0.001 | 0.333 | 0.042 |
| `per_archetype`: tuned settings, per segment | 0.278 ± 0.005 | -0.014 ± 0.001 | 0.351 | 0.357 |
| `per_archetype_len3` | 0.266 ± 0.003 | -0.026 ± 0.001 | 0.342 | 0.338 |
| `per_archetype_sum`: untuned settings, per segment | 0.285 ± 0.005 | -0.006 ± 0.001 | 0.350 | 0.086 |
| item-kNN (tuned, 400 neighbours) | 0.292 ± 0.005 | +0.000 ± 0.001 | 0.354 | 0.201 |
| LightGCN (`default` of the ablation study) | 0.318 ± 0.007 | +0.027 | 0.389 | 0.529 |

- **Tuned rules tie with item-kNN** (Δ +0.000 ± 0.001). With one game on each side and the
  maximum confidence, a rule score is a directional co-ownership similarity, which is what
  item-kNN computes. LightGCN stays ahead of both (+0.027, better on every seed).
- **Two-game antecedents do not help here** (-0.005, worse on every seed), against the
  textbook expectation. A likely reason: pairs that clear the support threshold are mostly
  popular games owned together, so their rules repeat what single-game rules already say,
  with noisier confidence.
- **Per-archetype rules trade accuracy for breadth.** With the tuned settings they cost
  0.014 nDCG but quadruple coverage (0.36 vs 0.09): each segment's rules surface games that
  are typical of that kind of player but too rare overall to clear the global thresholds.
  With the untuned settings (sum over length-3 rules), segmenting helps instead: +0.012
  over the same settings globally (`per_archetype_sum` vs `untuned`). Settings were tuned for
  global rules only, so per-segment tuning may close the gap.
- Mining takes seconds; per-archetype runs take 45-90 s, mostly fitting archetypes on the
  segment run's vectors (those runs saved none).

## Evaluation (`archetyperec/eval/metrics.py`)

Every game a user has not seen in training is ranked (full-catalogue ranking, no
sampled negatives). Reported for each K: recall, precision, hit rate, nDCG, catalogue
coverage, plus MRR.

## Archetypes (`archetyperec/archetypes/`)

`aa.py` is the archetypal-analysis solver from the CMPE 255 short story
([repository](https://github.com/anita-agasaveeran/Assignment5)): alternating FISTA projected
gradient steps, FurthestSum / AA++ initialisation. `profile.py`:

- subtracts the average user vector first (`archetypes.center: false` turns it off). The
  fit itself barely changes: archetypes are convex mixes of users and every user's weights
  sum to 1, so shifting all vectors shifts the archetypes with them, and the weights and
  remixes stay the same (ablation, 3 seeds: variance explained 0.306 either way). What
  changes is how archetypes are described. Uncentred, every archetype also carries the
  average player, so their game scores correlate at 0.54 and their top-15 lists share
  about 30% of games; centred, 0.05 and none. Centring makes each archetype's top
  games what sets it apart from the average player;
- fits K archetypes on up to 20,000 user vectors (3 restarts, best fit kept, up to
  1,000 iterations with early stopping; 100 iterations was not enough), then computes
  weights for every user;
- leaves the 1% of users furthest from the average user out of the fit
  (`archetypes.trim: 0.01`; 0 turns it off). FurthestSum starts each archetype at an
  outermost point, so without it a few dozen very distinctive players (WWII tactics, VR,
  classic DOOM) each claimed an archetype that led for under 0.1% of players. The users
  left out still get weights and remixes, and variance explained is measured on everyone;
- describes each archetype by its top games (highest `a_k · v_i`) and its
  over-represented tags (tag share among its top 100 games divided by catalogue share);
- **remixes** a user: moving the weights from `s` to `w` moves the user vector by
  `(w - s) @ A`, so unchanged weights return exactly the original recommendations;
- **explains each recommendation** (`explain=True`, or `?explain=true` in the API). A user
  vector is `c + s @ A + r`: the average user, the archetype mix, and what the mix leaves
  out. A game's score `v · x` is linear in that, so it splits exactly into
  `average_player` (`v · c`), one `contribution` per archetype (`s_k (a_k · v)`, largest
  first, with its weight) and `other` (`v · r`); the parts add up to the score, and
  `main_archetype` is the one adding most. On the served model (top 10 of 2,000 players)
  the average player gives about three quarters of a score, and the archetypes a median
  39% of the rest, so most of what makes a list personal is shared with an archetype.
  Remixes are explained with the new weights, and new visitors with their folded-in ones.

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
and both take `explain=True`. They return `items` (as `recommend`, never one of the given games), `archetypes` (the
visitor's weights, as `user_archetypes`), `n_input` (distinct games used) and `warning`
(set when fewer than `fold_in.min_items` = 3 games were given). Duplicates are ignored, an
empty list raises `ValueError`, and unknown IDs raise `UnknownItemsError` (a `KeyError`
whose `item_ids` lists all of them).

`python -m archetyperec fold-in --run-dir <run>` measures it on two groups of players
(the `players` column). It compares `popularity`, `itemknn` (scored from the same games),
`mean` and `bpr`, from a random 3, 5, 10 or all of each player's games. It uses the run's own
split (`split` in its `config.yaml`), so ablation and final runs, which re-split the data per
seed, are scored on their own test games. Output: `<run>/fold_in.csv` and
`results/fold_in/<run>.csv`.

- **`cold`: players the model never saw.** Train with `--set split.cold_user_frac=0.1` to
  use Part A's cold-start split (`archetyperec/data/cold_start.py`): 10% of players are
  left out of training entirely, and each one's games are split into `cold_query` (what
  they tell the model, `split.cold_query_frac` = half) and `cold_target` (what it should
  recommend, with every query game excluded). This is how a real new visitor is served.
- **`warm`: a stand-in that works on any run.** Every training player's learned vector is
  ignored and rebuilt from their training games, and their test games are ranked as in
  `train`. This is optimistic, since the game vectors were trained on these players' games.
  It adds `learned` (the run's own vectors) and, for folded-in vectors, how far their
  archetype weights are from the learned ones (`arch_tv`, total-variation distance) and how
  often the main archetype matches (`arch_same_top`).

Full data, tuned LightGCN (`lightgcn_cold`), 5,639 held-out players (median 13 games given,
13 hidden), test nDCG@20:

| Games given | popularity | item-kNN | mean | bpr | bpr − item-kNN (95% CI) |
|---|---|---|---|---|---|
| 3 | 0.352 | 0.371 | 0.383 | **0.384** | +0.013 (+0.010 to +0.015) |
| 5 | 0.352 | 0.387 | 0.386 | **0.393** | |
| 10 | 0.352 | 0.397 | 0.387 | **0.407** | +0.010 (+0.008 to +0.013) |
| all (median 13) | 0.352 | 0.401 | 0.386 | **0.427** | +0.027 (+0.024 to +0.029) |

`bpr` uses the fold-in settings tuned for this model (see Hyperparameter tuning). It beats
popularity at every size (+0.032 from 3 games, +0.076 from all) and item-kNN by a small,
significant margin; from 3 games it ties `mean` (+0.001). These numbers are higher
than the usual test nDCG because half of each library is hidden (13 games per player rather
than about 20% of it), so compare methods within the table, not with other tables. CIs are
a paired bootstrap over players. Holding out 10% of players costs the model nothing on the
rest (nDCG@20 0.330, as in the served run).

On the warm stand-in, `bpr` from all training games gives 0.325 against 0.330 for the
learned vectors, and 0.277 from 3 games (popularity 0.250). With the settings chosen on the
dev sample's pre-tuning model it gave 0.306; there it had matched the learned vectors:

Dev sample, warm stand-in, test nDCG@20 (the item-vector run is `lightgcn` from the table below):

| Games given | popularity | item-kNN | mean | bpr | learned |
|---|---|---|---|---|---|
| 3 | 0.254 | 0.246 | 0.277 | **0.278** | |
| 5 | 0.254 | 0.266 | 0.280 | **0.288** | |
| 10 | 0.254 | 0.279 | 0.281 | **0.300** | |
| all (median 19) | 0.254 | 0.286 | 0.281 | **0.318** | 0.317 |

With every training game, `bpr` gives the same main archetype as the learned vector for
87% of users on dev (`mean`: 76%) and 63% on the full data; from 3 games, 55% and 42%.

Archetype names are placeholders (`Archetype 1` ...) until someone writes real ones.

On the synthetic data, where four archetypes are planted with two favourite genres
each, the fitted archetypes recover all four genre pairs.

## Results

[`configs/final.yaml`](configs/final.yaml) is an ablation spec (see Ablation study) for
the final runs, 3 seeds each, every model on the same split per seed:

| Variant | What |
|---|---|
| `default` | tuned LightGCN (see Hyperparameter tuning); `final_default_s0` is the run to serve |
| `popularity`, `itemknn`, `svd` | the baselines, tuned (`knn_neighbors` 400, `svd_dim` 4) |
| `ease` | EASE with `ease_lambda` 300, tuned on the full data's validation split (added after the study) |
| `lightgcn_untuned`, `itemknn_untuned`, `svd_untuned` | the previous defaults, to check that the dev-sample tuning carries over |
| `outliers_off` | cleaning without outlier removal (a data variant: different test set) |

The summary's Δ columns are each variant minus tuned LightGCN, seed by seed, and
`per_user/` holds every run's per-user test metrics for paired significance tests. The
runs were trained on an Apple M4 Pro GPU (see Training on a GPU): tuned LightGCN took
about 40 minutes (27 s per epoch), pre-tuning LightGCN about 26 minutes, and each seed
about 2 hours 10 minutes in all. On a free Colab T4 each LightGCN run takes roughly 30-60
minutes, and a session may not fit all 3 seeds. Either way the study resumes where it
stopped.

### Full dataset

`configs/default.yaml` (the tuned settings), `configs/final.yaml` for the 3-seed study.

| Cleaning step | Users | Games | Interactions |
|---|---|---|---|
| raw | 70,912 | 10,978 | 5,153,209 |
| after removing 715 bot-like accounts (1%) | 70,197 | 10,768 | 5,056,780 |
| games with metadata (1,747 games without it, 17% of interactions) | 68,090 | 9,021 | 4,212,862 |
| at least 30 minutes played | 66,797 | 7,786 | 2,268,483 |
| k-core (5 games per user, 10 users per game) | **56,391** | **4,800** | **2,234,249** |

Density is 0.83%. Split: about 1.61M train, 197k validation and 425k test interactions
(each seed draws its own split of every user's games).

Test set, full-catalogue ranking, mean over 3 seeds (± std over seeds for nDCG@20). Δ is
the paired difference from tuned LightGCN, seed by seed (mean ± std):

| Model | Recall@20 | nDCG@20 | Recall@50 | nDCG@50 | Coverage@20 | Δ nDCG@20 | Train time |
|---|---|---|---|---|---|---|---|
| **LightGCN, tuned** | **0.397** | **0.330 ± 0.001** | **0.554** | **0.381** | 36.3% | | 40 min (M4 Pro GPU) |
| LightGCN, pre-tuning | 0.385 | 0.319 ± 0.001 | 0.539 | 0.370 | 52.6% | −0.011 ± 0.001 | 26 min |
| EASE, tuned (λ 300) | 0.422 | 0.354 ± 0.001 | 0.582 | 0.405 | 26.9% | +0.024 ± 0.001 | 1 s (CPU) |
| item-kNN, tuned (400 neighbours) | 0.348 | 0.290 ± 0.001 | 0.490 | 0.336 | 18.7% | −0.040 ± 0.001 | 0.5 s (CPU) |
| item-kNN, pre-tuning (100) | 0.340 | 0.286 ± 0.001 | 0.478 | 0.331 | 18.5% | −0.044 ± 0.001 | 0.4 s |
| PureSVD, tuned (4 factors) | 0.335 | 0.276 ± 0.001 | 0.482 | 0.323 | 2.9% | −0.054 ± 0.000 | 0.2 s |
| PureSVD, pre-tuning (8) | 0.315 | 0.250 ± 0.001 | 0.467 | 0.299 | 4.6% | −0.080 ± 0.001 | 0.1 s |
| popularity | 0.301 | 0.250 ± 0.001 | 0.436 | 0.294 | 1.4% | −0.080 ± 0.000 | 0 s |

- **EASE is the most accurate model**, ahead of tuned LightGCN by +0.024 nDCG@20 (7%) in
  every seed (seed 0: 95% interval over players +0.022 to +0.024), and it trains in about a
  second on the CPU. It leads in every library-size group, by +0.016 to +0.030, most for
  large libraries. Its top-20 lists cover less of the catalogue (27% against 36%). It has no
  player vectors, so it cannot be explained with archetypes, remixed or folded in the same
  way; LightGCN stays the served model for that reason.
- **EASE is weak for new visitors with few games.** It can score a held-out player straight
  from their games (games times its weight matrix). On the 5,639 cold-start players it
  beats BPR fold-in from all given games (0.441 vs 0.427, +0.014, 95% CI +0.010 to +0.017)
  but loses from 10 (−0.013), 5 (−0.044) and 3 games (0.311 vs 0.384, −0.072), where it
  falls below popularity (0.352): a short list gives its weights too little to work with.
  `scripts/ease_cold_check.py`, output in `results/ease_cold_check.txt`.
- Tuned LightGCN's nDCG@20 is 14% above tuned item-kNN and 32% above popularity. The
  paired per-user differences are clear in every seed: 95% bootstrap intervals over
  players of +0.039 to +0.042 against item-kNN and +0.078 to +0.081 against popularity
  (seed 0). Against item-kNN, LightGCN ranks better for 54% of players and worse for 28%
  (the rest tie).
- **The dev-sample tuning carries over.** The gains on the full data match the dev
  sample's: LightGCN +0.011 (dev +0.011), PureSVD +0.026 (dev +0.027), item-kNN +0.004
  (dev +0.004). Tuned LightGCN beats pre-tuning LightGCN in every seed (paired intervals
  +0.009 to +0.013) and for 43% of players against 35% for whom it is worse.
- **Tuning traded catalogue coverage for accuracy.** Tuned LightGCN's top-20 lists use
  36% of the catalogue against 53% before tuning; on the dev sample the drop was smaller
  (53% to 47%). It is still far broader than the baselines.
- **Tuning also cured the overfitting.** Pre-tuning LightGCN peaks at epoch 28 on average
  (25-30) and then degrades while the training loss keeps falling; tuned LightGCN, with
  36 times the L2 penalty, keeps improving until epoch 73 (65-85).
- **Outlier removal makes no measurable difference** to accuracy: without it nDCG@20 is
  0.329 ± 0.002 and coverage 34.5%. These runs keep 56,480 players and 5,001 games, so
  their test set differs and the comparison is approximate. One of them stopped at the
  120-epoch cap while still improving slightly.
- By library size (tuned LightGCN, 3 seeds): nDCG@20 0.286 for players with 5 or fewer
  known games, 0.301 for 6-10, 0.329 for 11-20, 0.340 for 21-50 and 0.355 above 50. The
  lead over item-kNN grows from +0.002 to +0.057 across these groups. 15% of players get
  no test game in their top 20, 49% of those with 5 or fewer games.
- The earlier single run of the pre-tuning settings on a Colab T4 (split seed 42, 33
  minutes) scored 0.319, the same as `lightgcn_untuned` here.

Six archetypes (`archetypes.k: 6`, `archetypes.trim: 0.01`, served run `final_default_s0`)
explain 22.4% of the variance of the centred user vectors:

| # | Leads for | Mean weight | Over-represented tags | Example top games |
|---|---|---|---|---|
| 1 | 17.0% | 0.17 | 2D, Great Soundtrack, Difficult | Super Meat Boy, The Binding of Isaac, FEZ, Bastion |
| 2 | 16.6% | 0.16 | Massively Multiplayer, Free to Play, PvP | Trove, Unturned, Brawlhalla, Robocraft |
| 3 | 19.8% | 0.18 | Hidden Object, Point & Click, Casual | Heroes of SoulCraft, Pyramid Raid, Soccer Manager |
| 4 | 21.6% | 0.19 | Atmospheric, Shooter, Third-Person Shooter | Tomb Raider, Max Payne 3, BioShock Infinite, Hitman: Absolution |
| 5 | 15.1% | 0.16 | Realistic, Sandbox, Simulation | Kerbal Space Program, Cities: Skylines, Prison Architect, Arma 3 |
| 6 | 9.9% | 0.14 | Warhammer 40K, Magic, Fantasy | Torchlight II, XCOM: Enemy Unknown, Dawn of War II, Divinity: Original Sin |

Fitted on every player, the tuned vectors gave unbalanced archetypes: 15.7% of variance,
two broad archetypes leading for 93% of players and three niches (WWII tactics, VR, classic
1990s shooters) for under 0.1% each, at every K from 3 to 10. A few dozen very distinctive
players were enough to hold an archetype each. Leaving the 1% furthest from the average out
of the fit (see Archetypes above) fixes this at every K tried:

| K | Variance explained, untrimmed | Variance explained, 1% left out | Smallest share led, 1% left out | Largest score corr., 1% left out |
|---|---|---|---|---|
| 4 | 13.2% | 16.7% | 20.0% | 0.16 |
| 5 | 14.3% | 19.8% | 12.9% | 0.25 |
| 6 | 15.7% | 22.4% | 9.9% | 0.31 |
| 7 | 17.1% | 24.7% | 8.9% | 0.35 |
| 8 | 20.1% | 27.0% | 4.1% | 0.32 |

At K = 6 the players kept are fitted better (22.9% vs 15.8%), and the 1% left out lose
little (14.0% vs 14.7%). Leaving out 5% gave about the same (22.1%). K = 7 adds an
action-RPG/Dark Souls archetype. Archetype 3 is the weakest: its top games are little-played
free-to-play and bundle titles, probably players with few real games. A player with 21 games,
led 68% by archetype 4 and 27% by archetype 3, gets Garry's Mod, PAYDAY 2 and Half-Life 2;
moved fully to archetype 1 they get The Binding of Isaac, Super Meat Boy and Terraria, to
archetype 5 Kerbal Space Program and Rust, and to archetype 6 Civilization V, XCOM and
Torchlight II. To compare settings without retraining:
`python -m archetyperec archetypes --run-dir artifacts/ablations/final/final_default_s0 --k 4 5 6 7 8 --set archetypes.trim=0.05`.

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

### Results: dev sample, 3 seeds

`configs/ablations.yaml`: 75 runs, 80 epochs each, about 1.5 hours on a laptop CPU. Test
metrics, mean ± std over seeds. Δ is the paired difference from `default` (seed by seed),
mean ± std.

| Variant | nDCG@20 | Δ vs default (paired) | Recall@20 | Coverage@20 | Best epoch |
|---|---|---|---|---|---|
| `default` | 0.318 ± 0.007 | — | 0.389 | 0.529 | 41 |
| `layers_0` | 0.274 ± 0.005 | -0.044 ± 0.001 | 0.337 | 0.369 | 8 |
| `layers_1` | 0.307 ± 0.006 | -0.011 ± 0.001 | 0.377 | 0.472 | 16 |
| `layers_2` | 0.314 ± 0.006 | -0.004 ± 0.001 | 0.386 | 0.484 | 25 |
| `layers_4` | 0.320 ± 0.006 | +0.002 ± 0.001 | 0.392 | 0.578 | 68 |
| `edge_dropout_0.1` | 0.318 ± 0.007 | -0.000 ± 0.001 | 0.389 | 0.526 | 41 |
| `edge_dropout_0.2` | 0.319 ± 0.007 | +0.001 ± 0.001 | 0.391 | 0.543 | 47 |
| `neg_popularity` | 0.277 ± 0.004 | -0.041 ± 0.004 | 0.343 | 0.372 | 8 |
| `dim_32` | 0.313 ± 0.006 | -0.005 ± 0.001 | 0.384 | 0.556 | 68 |
| `dim_128` | 0.320 ± 0.007 | +0.002 ± 0.000 | 0.392 | 0.538 | 32 |
| `reg_1e-5` | 0.314 ± 0.009 | -0.004 ± 0.003 | 0.386 | 0.466 | 33 |
| `reg_1e-3` | 0.326 ± 0.007 | +0.008 ± 0.002 | 0.396 | 0.523 | 73 |

- **Graph propagation is what makes LightGCN work.** With 0 layers (plain matrix
  factorization with BPR) nDCG@20 drops by 0.044 and coverage by 0.16. Each layer helps
  less than the one before. A 4th layer adds only 0.002 and needs 68 epochs instead of 41.
- **Stronger regularization is the one clear win** (+0.008, better on every seed). Its best
  epoch, 73 of 80, means it was still improving: tuning should try `reg` above 1e-3 with
  more epochs.
- **Edge dropout does nothing measurable on dev** (within ±0.001). It may matter more on the
  full data, where the base model overfits after epoch 25.
- **Popularity negatives hurt** (-0.041), and lower coverage too: validation nDCG peaks
  at epoch 8 and early stopping keeps that model.
- Embedding size: 32 is slightly worse, 128 slightly better than 64.

LightGCN's design choices, each undone on its own (see Design options above):

| Variant | nDCG@20 | Δ vs default (paired) | Recall@20 | Coverage@20 | Best epoch |
|---|---|---|---|---|---|
| `default` | 0.318 ± 0.007 | — | 0.389 | 0.529 | 41 |
| `loss_bce` | 0.314 ± 0.005 | -0.004 ± 0.002 | 0.386 | 0.448 | 63 |
| `transform` | 0.295 ± 0.009 | -0.023 ± 0.007 | 0.362 | 0.423 | 29 |
| `leaky_relu` | 0.319 ± 0.008 | +0.001 ± 0.001 | 0.390 | 0.467 | 44 |
| `ngcf_style` (transform + LeakyReLU) | 0.294 ± 0.012 | -0.024 ± 0.008 | 0.362 | 0.392 | 33 |
| `norm_left` | 0.313 ± 0.007 | -0.005 ± 0.001 | 0.388 | 0.643 | 41 |
| `combine_last` | 0.286 ± 0.006 | -0.032 ± 0.001 | 0.350 | 0.167 | 79 |

- **The per-layer weight matrices are what hurts** (-0.023, worse on every seed), alone or
  with LeakyReLU (NGCF-style, -0.024). They also stop improving sooner (best epoch 29 vs 41):
  with ID embeddings as the only input they add parameters to fit, not information. This
  is LightGCN's argument, measured.
- **LeakyReLU alone changes nothing** in accuracy (+0.001 ± 0.001) but lowers coverage
  (0.47 vs 0.53), so leaving it out, as LightGCN does, costs nothing and keeps the model
  simpler.
- **Using only the last layer is the worst choice** (-0.032) and collapses coverage to 0.17:
  deep-layer embeddings are over-smoothed toward popular games, and averaging in layer 0
  keeps each user's own signal. Its best epoch, 79 of 80, means it was still improving, so
  part of the gap is slower training, but its coverage shows the smoothing.
- **BPR beats BCE slightly** (-0.004 ± 0.002, worse on every seed) and BCE learns more
  slowly (best epoch 63) with lower coverage: the ranking metrics reward the pairwise
  objective.
- **Symmetric normalization is slightly more accurate** (left: -0.005 ± 0.001, worse on
  every seed), but left normalization covers far more of the catalogue (0.64 vs 0.53). With
  D^-1/2 A D^-1/2 a game's propagated vector is a sum over its owners divided by
  sqrt(degree), so its length grows with popularity and popular games score higher; with
  D^-1 A it is the plain average of its owners, whatever their number. Popularity is
  predictive on this data, so the symmetric form wins on nDCG and loses on coverage.

Data variants change the users, games or positives, so their numbers are on **different test
sets** and are not comparable with `default` or with each other:

| Variant (own test set) | Users | Games | nDCG@20 | Recall@20 | Coverage@20 |
|---|---|---|---|---|---|
| `default` | 4,228 | 1,639 | 0.318 ± 0.007 | 0.389 | 0.529 |
| `outliers_off` | 4,163 | 1,624 | 0.320 ± 0.003 | 0.392 | 0.526 |
| `min_playtime_0` | 4,443 | 2,962 | 0.351 ± 0.001 | 0.364 | 0.538 |
| `min_playtime_120` | 4,024 | 1,120 | 0.324 ± 0.001 | 0.425 | 0.619 |
| `kcore_3_5` | 4,540 | 2,448 | 0.314 ± 0.005 | 0.382 | 0.404 |
| `kcore_10_20` | 3,604 | 1,082 | 0.331 ± 0.002 | 0.379 | 0.742 |

- Counting every owned game (`min_playtime_0`) raises nDCG but lowers recall: users hold
  more test games, and unplayed purchases are noisier positives.
- A smaller catalogue (`kcore_10_20`, `min_playtime_120`) makes coverage easy, so coverage
  is not comparable across these rows.
- `outliers_off` on dev mostly measures a different sample. The 5,000 users are drawn after
  outlier removal, so turning it off draws other users, only about 50 of whom are outliers
  (1% of all users). The outlier ablation needs the full data to mean anything.

Archetypes (K = 5, refitted on the `default` vectors): variance explained 0.306 ± 0.010
centred and 0.306 ± 0.010 uncentred; the largest score correlation between two archetypes is
0.05 centred and 0.54 uncentred (see Archetypes above).

## Hyperparameter tuning (`archetyperec/tune.py`)

```bash
python -m archetyperec tune --config configs/dev.yaml --model lightgcn --trials 60 --set model.epochs=120
python -m archetyperec tune --config configs/dev.yaml --model svd          # every svd_dim, 2-64
python -m archetyperec tune --config configs/dev.yaml --model itemknn      # every knn_neighbors value
python -m archetyperec tune --model ease                                   # every ease_lambda, full data (3 s each)
python -m archetyperec tune --model fold_in --run-dir artifacts/lightgcn_cold --trials 40   # new-player settings of a trained run
python -m archetyperec ablate --spec results/tuning/lightgcn_dev/confirm.yaml   # tuned vs. default on test
```

Each trial trains one model on the prepared split and is scored on **validation** nDCG@20
(`eval.select_metric`); tuning never reads the test split. Search spaces (`SPACES` in
`tune.py`):

| Model | Parameters | Sampler |
|---|---|---|
| LightGCN | `dim` ∈ {32, 64, 128, 256}, `layers` 1-4, `lr` 1e-4-1e-2 (log), `reg` 1e-6-1e-2 (log), `batch_size` ∈ {1024, 2048, 4096}, `edge_dropout` 0-0.3 | TPE (multivariate, 10 random start-up trials) with a median pruner |
| PureSVD | `svd_dim` ∈ {2, 4, ..., 64} | grid: every value once |
| item-kNN | `knn_neighbors` ∈ {20, 50, 100, 200, 400} | grid: every value once |
| EASE | `ease_lambda` ∈ {10, 30, 100, 300, 1000, 3000, 10000} | grid: every value once |
| association rules | `assoc_min_support` ∈ {0.005, 0.01, 0.02, 0.05}, `assoc_min_confidence` ∈ {0.05, 0.1, 0.2}, `assoc_max_len` ∈ {2, 3}, `assoc_metric` ∈ {confidence, lift}, `assoc_agg` ∈ {sum, max} | grid: all 96 once |
| BPR fold-in (`FOLD_IN_SPACE`) | `fold_in.steps` ∈ {100, 200, 400}, `lr` 1e-3-1e-1 (log), `reg` 1e-4-1e-1 (log), `prior` 0.1-30 (log) | TPE; the run's current settings are trial 0, as the baseline |

LightGCN reports its validation score at every evaluation epoch, and the median pruner
stops a trial that is below the median of earlier trials at the same epoch (after 5
trials and the first 3 evaluations). Early stopping (`model.patience`) still applies within
a trial. The baselines are tuned too, so the comparison with LightGCN is fair.

The study lives in SQLite (`results/tuning/<study>/study.db`), so an interrupted study
resumes, and `--trials` is a total: rerunning with a larger number adds the difference.
Resuming with different fixed settings (`--config`, `--set`) is refused. Output, next to
the database:

- `trials.csv`: one row per trial: state (complete or pruned), parameters, every
  validation metric, seconds, epochs run and best epoch;
- `intermediate.csv`: validation score per trial and evaluation epoch (pruning curves);
- `history.csv`: score and best-so-far per finished trial (optimization history);
- `importance.csv`: fANOVA parameter importance (LightGCN);
- `best.yaml`: the best settings as dotted keys for `--set`;
- `confirm.yaml`: an ablation spec with `default` and `tuned` variants, so the tuned
  settings are checked on test with paired seeds after selection.

Optuna's own plots work on the database: `optuna.visualization.plot_param_importances(
optuna.load_study(study_name="lightgcn_dev", storage="sqlite:///results/tuning/lightgcn_dev/study.db"))`.
Every trial is also logged to TensorBoard's HParams tab: `tensorboard --logdir runs/tuning`.

### Results: dev sample

Studies on `configs/dev.yaml` (LightGCN with `--set model.epochs=120`), CPU. LightGCN: 60
trials, 21 finished and 39 pruned, 20 minutes in all (7 of them on pruned trials); the
baselines took seconds. Then each study's `confirm.yaml` compared the best setting with the current default on
**test**, 3 seeds, paired (default and tuned share every split).

| Model | Best setting (validation) | Val nDCG@20, default → tuned | Test nDCG@20, default → tuned | Δ test nDCG@20 (paired) | Δ test coverage@20 |
|---|---|---|---|---|---|
| LightGCN | `dim` 128, `layers` 2, `lr` 7.9e-3, `reg` 3.6e-3, `batch_size` 4096, `edge_dropout` 0.16 | 0.233 → 0.245 | 0.318 ± 0.007 → 0.329 ± 0.006 | +0.011 ± 0.001 | −0.054 |
| PureSVD | `svd_dim` 4 (default 8) | 0.186 → 0.206 | 0.249 ± 0.003 → 0.275 ± 0.004 | +0.027 ± 0.002 | −0.029 |
| item-kNN | `knn_neighbors` 400 (default 100) | 0.211 → 0.214 | 0.287 ± 0.005 → 0.292 ± 0.005 | +0.004 ± 0.001 | +0.008 |

- Tuning helps every model and the order is unchanged: tuned LightGCN (0.329) is still
  ahead of tuned item-kNN (0.292), tuned SVD (0.275) and popularity (0.254). The lead over
  the best baseline grows slightly, from +0.031 (both at default) to +0.037 (both tuned).
- LightGCN's gain comes mainly from **much stronger regularization** with a higher learning
  rate: fANOVA importance is `reg` 0.41, `lr` 0.25, `layers` 0.19, `edge_dropout` 0.12,
  `dim` 0.02, `batch_size` 0.01. This matches the ablation lead (`reg_1e-3` was the only
  variant above default and still improving at 80 epochs). Edge dropout made no
  difference in the ablation at the default `reg`, yet the top 5 trials all use 0.15-0.25.
- The top trials agree: all of the best 5 use `dim` 128, `layers` 2, `batch_size` 4096,
  `lr` 7.9-9.5e-3 and `reg` 2.0-3.9e-3 (val 0.2367-0.2381), so the optimum is a broad
  region, not a lucky point.
- Both tuned SVD and tuned LightGCN cover fewer games in their top 20 (coverage −0.03 and
  −0.05): tuning for nDCG trades some catalogue coverage. Item-kNN with more neighbours
  covers slightly more.
- Caveat on the pruner: it compares trials at the same epoch, so slow starters (low `lr`)
  are stopped early (39 of 60 trials, 27 of them at epoch 12). The study is therefore biased
  toward fast-learning settings; that is the intended trade-off for the time budget, but
  low-`lr`/long-training settings are under-explored.
- EASE (added later) picks λ = 300 on both the dev sample (val 0.232) and the full data
  (val 0.255), and every value from 100 to 1,000 is within 0.003 on the full data.
- The full-data runs confirmed these settings (3 seeds: LightGCN +0.011 ± 0.001, PureSVD
  +0.026, item-kNN +0.004; see Results), so `configs/default.yaml` now uses them, with
  `epochs` 120 because the tuned model trains longer.

### Results: fold-in settings (full data)

`tune --model fold_in --run-dir <run>` keeps a trained run's game vectors fixed and searches
the BPR fold-in settings. Each trial rebuilds 6,000 random training players from 3, 10 or
all of their training games and ranks their **validation** games; the score is the mean
nDCG@20 over the three sizes. Neither test games nor the held-out players of a cold-start
run are read. On `lightgcn_cold` (tuned LightGCN, full data), 40 trials took 32 minutes on the CPU:

| | `steps` | `lr` | `reg` | `prior` | Val nDCG@20 (mean of 3, 10, all) |
|---|---|---|---|---|---|
| before (chosen on the pre-tuning dev model) | 200 | 0.01 | 0.03 | 3 | 0.214 |
| tuned | 400 | 0.011 | 0.026 | 1.3 | 0.222 |

- **A weaker pull toward the mean is most of the gain** (fANOVA importance: `prior` 0.72,
  `reg` 0.19, `lr` 0.09, `steps` 0.01). The tuned model's vectors fit a full library better
  when the fold-in may move further from the plain mean.
- **On test, for the 5,639 held-out players**, tuned minus before, paired 95% CI: +0.013
  (+0.011 to +0.014) from all their given games, +0.007 (+0.005 to +0.008) from 10, and
  −0.001 (−0.002 to +0.000) from 3. Re-folded training players now reach 0.325 against
  0.330 for their learned vectors (before: 0.306).
- All of the best 8 trials use 400 steps, the top of the grid, though `steps` matters least;
  more steps were not tried.
- `configs/default.yaml` and the served run use the tuned values; the code defaults stay
  for the dev configs.

## Diversity re-ranking (`archetyperec/models/rerank.py`)

Maximal marginal relevance (MMR) re-orders each player's top 100 games, picking next the
game with the highest `(1 - diversity) * relevance - diversity * (similarity to the games
already picked)`, where relevance is the model's score rescaled to [0, 1] per player.
`diversity = 0` is the model as trained. Two similarities:

- **`vectors` (default):** cosine similarity of the model's game vectors, i.e. games played
  by the same people. Lists spread across audiences, which pushes out the popular games
  everyone plays. It needs no metadata, but the variety is not one a player can name.
- **`tags`:** Jaccard similarity of the games' genres and Steam tags. Lists spread across
  kinds of game, a variety a player can see, but popularity barely moves. It depends on
  user-voted tags, and broad ones ("Singleplayer") are on most games.

```bash
python -m archetyperec rerank --run-dir <run> [--similarity vectors|tags] [--diversity 0 0.3 0.5]
```

Each setting is scored on validation and test, with the usual metrics plus `ild@k` (mean
pairwise Jaccard distance of the tags in a top k; 1 = no shared tags), `pop_share@k` (share
of the top k among the 100 most played training games), and the paired per-player change
in nDCG@20 against `diversity = 0` with a 95% bootstrap interval. `ild@k` is what `tags`
optimizes, so it rises by construction there; coverage and `pop_share` are independent of
both similarities.

Served model (`final_default_s0`), test:

| Similarity, diversity | nDCG@20 change (95% CI) | Coverage@20 | Top 20 among the 100 most popular | Tag distance (`ild@20`) |
|---|---|---|---|---|
| none (the model) | 0.3295 | 36.2% | 82.1% | 0.752 |
| vectors, 0.2 | +0.0006 (+0.0004 to +0.0008) | 39.1% | 80.6% | 0.755 |
| **vectors, 0.3** | +0.0002 (−0.0001 to +0.0005) | **43.2%** | **78.9%** | 0.758 |
| vectors, 0.5 | −0.0075 (−0.0081 to −0.0070) | 50.7% | 71.1% | 0.768 |
| vectors, 0.7 | −0.0668 | 57.4% | 49.0% | 0.785 |
| tags, 0.2 | +0.0001 (−0.0001 to +0.0004) | 37.9% | 82.3% | 0.764 |
| tags, 0.3 | −0.0010 (−0.0013 to −0.0007) | 39.6% | 82.1% | 0.772 |
| tags, 0.5 | −0.0080 (−0.0085 to −0.0075) | 46.1% | 80.3% | 0.798 |
| tags, 0.7 | −0.0327 | 53.2% | 75.1% | 0.831 |

- **Vectors at 0.3 is free.** It is the largest weight whose validation change includes
  zero (+0.0003, −0.0001 to +0.0006), and on test it wins back 7 points of the coverage that
  tuning cost (36% to 43%; untuned LightGCN covered 53%) with fewer of the most popular
  games, at no measurable accuracy cost.
- **Tags buy visible variety, not reach.** At the same small cost (0.5, about −0.008) tags
  reach a tag distance of 0.798 against 0.768, but cover less of the catalogue (46% vs 51%)
  and leave the popular share almost unchanged (80% vs 71%).
- **Past 0.5 accuracy falls fast** for both (vectors 0.7: −0.067).

Files: `results/ablations/final/rerank/final_default_s0_{vectors,tags}.csv`. Re-ranking is
an evaluation for now; the API does not apply it.

## API (`archetyperec/serving/api.py`)

`python -m archetyperec serve --run-dir <run>` starts FastAPI on port 8000 (docs at `/docs`).

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | status and counts |
| GET | `/model` | run name, model and test metrics |
| GET | `/archetypes` | every archetype with top games and tags |
| GET | `/users/{user_id}/recommendations?k=10&explain=false` | top unseen games; `explain=true` adds each score's split by archetype |
| GET | `/users/{user_id}/archetypes` | the user's archetype weights |
| POST | `/users/{user_id}/remix` | re-ranked games for body `{"weights": [...], "k": 10, "explain": false}` |
| POST | `/recommend` | recommendations for a visitor who is not in the dataset, from body `{"item_ids": [...], "k": 10, "weights": null, "explain": false}`; `weights` re-ranks with the remix sliders |
| GET | `/items/{item_id}/similar?k=10` | most similar games by vector |

The server loads only NumPy files from the run folder, so it needs no GPU or PyTorch at inference time.

## Deployment (`cloud/`, `frontend/`)

Training runs on SageMaker, inference on Lambda, the interface on Amplify. The split
follows from one property of the model: a saved run is a handful of NumPy arrays and a
Parquet file, and every endpoint is a dot product against them. Only training needs a
GPU, and only training is expensive.

![ArchetypeRec architecture](docs/img/architecture.svg)

### Inputs

| Input | Where it comes from | Size |
|---|---|---|
| Raw Steam interactions | UCSD dataset, fetched by `archetyperec download` | ~77 MB |
| Game metadata | same source; tags, genres, price, release year | - |
| Configuration | `configs/default.yaml`, or `dev.yaml` for the 5,000-player sample | - |
| Archetype count | `archetypes.k`, currently 6 | - |

### Outputs

| Output | Contents |
|---|---|
| Processed split | train, validation and test interactions, one row per player-game pair |
| Run folder | `embeddings.npz`, `ids.npz`, `seen.npz`, `archetypes.npz`, `archetypes.json`, `items.parquet`, `config.yaml`, `metrics.json` - 34 MB, eight files |
| Comparison table | test metrics for every model on one split, read by the pipeline quality gate |
| Serving image | 367 MB compressed in ECR; NumPy and FastAPI, no training stack |
| Live application | React single-page app on Amplify, calling a Lambda function URL |

The run folder carries no PyTorch checkpoint. Training writes the learned vectors out as
plain arrays, which is why inference needs neither a GPU nor the training dependencies.

### Key metrics

Served model (`final_default_s0`, LightGCN, 56,391 players, full-catalogue ranking over
4,800 games, held-out test split):

| Metric | @10 | @20 | @50 |
|---|---:|---:|---:|
| Recall | 0.2952 | 0.3964 | 0.5537 |
| nDCG | 0.3052 | **0.3295** | 0.3806 |
| Hit rate | 0.7671 | 0.8460 | 0.9158 |
| Coverage | 0.2465 | 0.3623 | 0.5813 |

MRR 0.5149. Six archetypes explain 22.4% of the variance in the player vectors; the
smallest is dominant for 9.9% of players and the largest for 21.6%.

**nDCG@20 is the selection metric** - early stopping, the model comparison and the
pipeline quality gate all use it. Coverage is reported alongside because accuracy alone
would describe a recommender that only ever suggests what is already popular.

EASE reaches a higher nDCG@20 than LightGCN (0.3536 against 0.3301, means over three seeds). LightGCN is still the
served model, because archetypes, remixing and new-visitor recommendations all need a
vector per player and EASE has none. The 0.024 is the price of an explainable system.

### Running it locally

```bash
make synthetic                                  # generated data, no download, ~1 minute
make data train compare                         # the real thing
make serve RUN_DIR=artifacts/final_lightgcn     # REST API on :8000, docs at /docs
```

```bash
cd frontend && npm install && npm run dev       # app on :5173, proxies /api to :8000
```

Or the API in a container, with a run mounted read-only:

```bash
RUN_DIR=artifacts/final_lightgcn docker compose up --build
```

### Running it on AWS

`cloud/README.md` has the full sequence and a deploy checklist. In outline:

```bash
python -m cloud.pipeline --role <role-arn> --bucket <bucket> --config configs/dev.yaml --start
```

`prepare`, then `train`, then `evaluate`, then the gate, then registration. The gate
reads test nDCG@20 for every model from the evaluation step and registers the trained
model only when LightGCN beats item-kNN, so a run that completes without learning
anything never reaches the registry.

Inference is a Lambda container behind a public function URL, because a static site
cannot sign the SigV4 request a SageMaker endpoint requires. It pulls the run from S3 on
the first request of a cold container, which takes ten to twenty seconds; the app shows a
waking state rather than an error while that happens.

### Reproducibility

Every pull request runs the test suite and a full synthetic pipeline - prepare, train,
save, serve, query - so a change that breaks training, serialisation or the API is caught
before review rather than after a merge. Pushes to `main` build the serving image.

`tests/test_serving_footprint.py` imports the API with PyTorch blocked at the module
loader. Moving the LightGCN import to the top of `models/__init__.py` would add about
2 GB to the deployed image and push it out of the free tier; the test makes that a
failure rather than a surprise.

### Cost

| Step | Instance | Typical | Cost |
|---|---|---|---|
| prepare | ml.m5.xlarge | 10 min | free tier |
| train | ml.g4dn.xlarge | 40 min | ~$0.50 |
| evaluate | ml.m5.xlarge | 5 min | free tier |
| inference | Lambda | per request | always free at this volume |
| hosting | Amplify | - | free for 12 months |

## Layout

```
archetyperec/
  config.py            all settings (dataclasses <-> YAML)
  cli.py               download | prepare | train | compare | archetypes | fold-in | ablate | tune | serve
  pipeline.py          prepare -> train -> evaluate -> archetypes -> save
  ablate.py            ablation study: config variants x seeds, mean ± std and paired deltas
  tune.py              Optuna studies on the validation split (LightGCN, SVD, item-kNN)
  data/                download, Steam parsing, cleaning, outliers, split, sparse matrices, synthetic data
  models/              popularity, item-kNN, PureSVD, LightGCN, association rules, new-user fold-in
  eval/metrics.py      ranking metrics
  archetypes/          AA solver and player profiles
  serving/             run artifacts and the REST API
configs/               default (full data), dev (5k users), synthetic (smoke test), ablations (study spec),
                       final (full-data final runs), assoc (association-rule study); the last two are ablation specs
notebooks/             colab_train.ipynb: full-data GPU run on Colab (the final runs used a Mac GPU instead)
docs/                  design_choices.md (why each loss, layer, augmentation... with evidence), model_card.md,
                       report/ (Methods section; ablation and tuning results write-up)
tests/                 pytest suite on synthetic data
```

Generated folders (`data/`, `artifacts/`, `runs/`) are git-ignored and rebuilt by the CLI.
`results/` is committed, except the per-player tables (`per_user/`, Parquet) and the Optuna
databases (`study.db`), which are large or rebuildable.

## Run folder

`artifacts/<run_name>/` holds `config.yaml`, `metrics.json` (validation history, test
metrics, data report), `per_user_test.parquet`, `history.csv` (LightGCN only),
`embeddings.npz`, `ids.npz`, `seen.npz`, `archetypes.npz`, `archetypes.json` and
`items.parquet`. Popularity, item-kNN and association-rule runs have no vectors, so their
folders hold only `metrics.json` and `per_user_test.parquet`, plus `rules.parquet` for
association rules (every rule with its game ids and titles, support, confidence, lift and
segment).

## Results folder

Every `train` (and each model in `compare`) also writes to `results/` (`results_dir` in
the config), which collects all runs in one place for analysis and plotting:

| File | Contents |
|---|---|
| `runs.csv` | one row per run: run name, model, finish time, device, train seconds, epochs run, best epoch, every config setting as a dotted column (`model.dim`, `data.min_playtime_minutes`, ...), and every validation (`val_`) and test (`test_`) metric. Rerunning a run name replaces its row |
| `per_user/<run>.parquet` | test metrics for every evaluated user (see below) |
| `rerank/<run>_<similarity>.csv` | written by `rerank`: one row per split and diversity, with the test metrics, `ild@k`, `pop_share@k`, and `delta`, `delta_lo`, `delta_hi` (paired change in nDCG@20 against no re-ranking, 95% CI) |
| `fold_in/<run>.csv` | written by `fold-in`: one row per input size and method, with the test metrics, `mean_input` (games given on average), `fold_in_seconds`, `arch_tv` and `arch_same_top` |
| `tuning/<study>/` | written by `tune`: `study.db`, `trials.csv`, `intermediate.csv`, `history.csv`, `importance.csv`, `best.yaml`, `confirm.yaml` (see Hyperparameter tuning) |
| `history/<run>.csv` | one row per epoch: `epoch`, `bpr_loss`, `seconds`, and `val_` metrics on evaluation epochs (LightGCN only) |

Per-user columns: `user_index`, `user_id`, `n_seen` (games already known: train +
validation), `n_heldout` (test games), `first_hit_rank` (1-based, 0 = no hit in the top
max(K)), `mrr`, `recall@K`, `precision@K`, `hit@K`, `ndcg@K` for each K, and `top_items`
(the top max(K) recommended item indices, best first; item index i is row i of the run's
`items.parquet`). Column means equal the aggregate test metrics, and runs on the same split
share user indices, so models can be compared user by user (paired bootstrap, Wilcoxon) and
split by user group (library size, dominant archetype).
