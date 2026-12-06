# CMPE 255 project plan for ArchetypeRec

How this repository gets from the shared ArchetypeRec base to the CMPE 255 term project.
The requirements come from the project rubric; the "should do" features come from the course
lectures and assignments.

## Where the base code stands against the rubric

| Rubric item | Status in the base | What's missing |
|---|---|---|
| End-to-end, runnable retrain and inference | ✅ CLI covers `prepare`, `train`, `compare`, `archetypes` and `serve` | Docker, a Makefile, CI, and committed results |
| Website doing inference in production | ❌ There is only a REST API | A frontend, deployed publicly |
| Cloud pipeline for training and evaluation | ❌ There is only a Colab notebook | Real cloud pipeline stages |
| Eval dashboards (TensorBoard) | ⚠️ Only loss and validation metrics are logged | HParams, embedding projector, test plots |
| 20% on metric visualizations | ❌ Only tables in the README | A whole visualization suite (section E) |
| Ablations and tuning | ⚠️ Some notes and one flag (`archetypes.center`) | Systematic studies and a tuning sweep |
| Split and augmentation principles | ⚠️ Random 70/10/20 split per user, no augmentation | Augmentation, a cold-start split, and a written justification |
| "Why these parameters" section in the app | ❌ | A design-choices page |
| CRISP-DM artifacts | ❌ | One document per phase |
| Inputs, outputs and key metrics written up | ⚠️ Scattered through the README | A dedicated section |
| Report, slides, 5–15 min video | ❌ | All three |
| Public GitHub repo | ❌ `cmpe255_archetype_rec` is **private** | Make it public |

---

## MUST DO (comes straight from the rubric)

### A. Methodology: CRISP-DM, stated clearly

Create `docs/crisp-dm/` with one file per phase, each listing its artifacts:

1. **Business understanding:** the problem (game discovery on Steam, and why the
   recommendations are unexplained black boxes), stakeholders, success criteria (for example,
   beat item-kNN on nDCG@20 while keeping coverage above X%), risks, and an inventory of
   resources.
2. **Data understanding:** a data card, the EDA notebook, a data-quality report
   (`data_report.json` already exists; turn it into plots).
3. **Data preparation:** the cleaning steps and why each one exists, outlier removal, k-core
   filtering, the split, augmentation.
4. **Modeling:** the candidate models, the tuning sweep, the ablations.
5. **Evaluation:** metrics, significance tests, failure modes, and a check back against the
   business criteria from phase 1.
6. **Deployment:** the cloud pipeline, the API and web app, plus monitoring and retraining.

State in the README, the report and the video that the project follows CRISP-DM. A short table
mapping it onto KDD and SEMMA also reuses the data-mining-process assignment.

### B. Data understanding (EDA notebook, executed, outputs committed)

- Distributions: playtime (heavy-tailed, on a log scale), library size, users per game. Also
  plot the popularity long tail and report sparsity.
- Metadata: tag and genre frequencies, price, release year, and how much is missing (1,747
  games have no metadata).
- Outliers: the IsolationForest score distribution, and a PCA or UMAP plot of the user
  features with flagged bot accounts highlighted.
- A funnel chart of the cleaning steps, built from the existing counts table.

### C. Data preparation additions

- **Split:** write down why the split is random per user (there are no timestamps). Add a
  **cold-start split where whole users are held out**; the web app's new-user feature
  (section F) needs it. Optional: the UCSD `australian_user_reviews` file has posted dates,
  which would allow a temporal evaluation on a subset.
- **Augmentation:** image-style augmentation doesn't apply to this data, so implement **edge
  dropout on the graph** (in the style of SGL or DropEdge), make negative sampling configurable
  (uniform vs. popularity-weighted), and run an ablation on both. The rubric names augmentation
  explicitly, so it has to appear.
- **Missing metadata:** games with no metadata are currently dropped, which removes 17% of
  interactions. Run an ablation comparing that with imputing their tags from developer, genre
  or co-ownership neighbours (the KNN imputation from the data-prep lecture).

### D. Modeling, tuning and ablations

- **Tuning:** an Optuna or grid sweep on `configs/dev.yaml` over `dim`, `layers`, `lr`, `reg`
  and `batch_size`, logged to the TensorBoard HParams plugin. The README already says stronger
  `reg` is the next thing to try, because the full run overfit after epoch 25.
- **Ablation table** (most of these are already config switches):
  - `layers=0`, which is plain MF-BPR, against 1, 2, 3 and 4 graph layers
  - with and without outlier removal (`data.outliers.enabled`)
  - `min_playtime_minutes` of 0, 30 or 120
  - k-core thresholds
  - edge-dropout augmentation on or off
  - archetype centering on or off (`archetypes.center`; the flag already exists)
  - choice of K for the archetypes (the `archetypes --k` sweep already exists)
- **Choice of player-type method** (this maps directly onto the clustering lectures): on the
  same user embeddings, compare archetypal analysis with k-means++ or bisecting k-means, a
  Gaussian mixture, Ward hierarchical clustering and HDBSCAN. Report silhouette,
  Davies–Bouldin, Calinski–Harabasz and the elbow. Then argue why AA wins on
  interpretability: pure extremes plus mixture weights, against hard cluster centres.

### E. Model-metric visualizations (worth 20% of the grade, so build this out fully)

Code change needed first: `evaluate()` has to return **per-user** metrics, not only means.

1. Training curves: BPR loss and validation nDCG/recall per epoch, with the early-stopping
   epoch marked.
2. Model comparison: grouped bars of recall, precision, hit rate and nDCG at K = 10, 20 and
   50, with bootstrap confidence intervals, plus a line chart of each metric against K.
3. Significance: a paired bootstrap or Wilcoxon test on per-user nDCG between LightGCN and
   each baseline.
4. Per-user distributions: a violin or histogram of nDCG@20 for each model.
5. Segment analysis: metrics by library-size bucket (light vs. heavy players), by how niche a
   user is, and by dominant archetype.
6. Beyond accuracy: catalogue coverage, popularity bias (average popularity of
   recommendations vs. of the user's own history), long-tail share, novelty, intra-list
   diversity by tags, personalization. Overlay how often each game is recommended on the
   popularity long-tail curve.
7. Tuning plots: a heatmap of `dim × reg` and Optuna's parallel-coordinates and
   parameter-importance plots.
8. An ablation bar chart showing each change as a Δ in nDCG@20.
9. Archetype plots: variance explained against K (from `summary.csv`), a 2D projection of
   users with the archetypes as the corners, UMAP or t-SNE coloured by dominant archetype, and
   a heatmap of tag lift by archetype.
10. In TensorBoard: the **Embedding Projector** for game vectors with tag and title metadata,
    the HParams dashboard, and test scalars.
11. Failure modes: users with zero hits, light users who get only popular games, and
    archetype 4, which turned out to be bundle games (already noted in the README).

Write every figure to a committed `results/` folder. `artifacts/` is gitignored, and graders
need to see results without running anything.

### F. Web app (the production inference demo)

The FastAPI layer already exists. Add a frontend: Streamlit is fastest; a React or Next.js app
looks more polished. Pages:

- **Recommend:** pick a dataset user ID, or **build my library**, where a visitor searches for
  a few games they play. Graders are not in the dataset, so this second path matters. It needs
  a new `POST /recommend` endpoint that builds a user vector from the chosen games' vectors,
  then computes archetype weights and recommendations.
- **Archetype explorer:** each archetype's top games, tag lifts and share of users.
- **Remix:** sliders over the archetype weights that re-rank recommendations live. This is the
  most distinctive feature to show in the video.
- **Similar games**
- **Model and metrics dashboard:** the plots from section E.
- **Design choices** (required by rubric item c): why BPR loss, why LightGCN has *no*
  activation functions or feature transforms, symmetric D^-½AD^-½ normalization, L2
  regularization, the Adam optimizer, embedding dimension, early stopping on nDCG@20, the
  edge-dropout augmentation, the 30-minute positive threshold, and why archetypes are centred
  first.
- **Data and CRISP-DM:** inputs, outputs and key metrics, with links to the docs.

### G. Cloud production pipeline (AWS suggested; GCP Vertex AI plus Cloud Run is equivalent)

- Data and run artifacts in S3.
- A **SageMaker Pipeline**:
  1. Processing step: `prepare`
  2. GPU Training step: `compare`, so all models train on the same split, with TensorBoard
     logs written to S3
  3. Processing step: evaluation and plots
  4. Condition step: continue only if nDCG@20 beats item-kNN
  5. Register the model
- Serving: a Docker image of the API on App Runner or ECS Fargate. Inference loads only NumPy
  files and needs no GPU, which is worth stating. The frontend goes on Amplify, or as a second
  container.
- GitHub Actions: run tests plus the synthetic pipeline on each PR; build and push the image
  to ECR on `main`.
- Record screenshots and screen captures of the pipeline runs for the video.

### H. Reproducibility and documentation

- A Dockerfile, a docker-compose file (API plus frontend), and Make targets:
  `make data train compare serve`.
- Pinned dependencies.
- Commit the executed notebooks **with their outputs**. `colab_train.ipynb` currently has 0
  of 21 cells with output.
- Add `docs/model_card.md`, `docs/data_card.md` and `docs/design_choices.md`.
- An architecture diagram in the README.
- A README section on **inputs, outputs and key metrics**.
- Links in the README to the live demo, video, slides and report.

### I. Report, slides, video

- **Report sections, weighted per the rubric:**
  - Abstract of at most 300 words
  - Introduction (10%)
  - Related work (10%): BPR, NGCF and LightGCN, PureSVD, archetypal analysis (Cutler &
    Breiman; Mørup & Hansen), explainable recommendation, and the Steam papers by Kang, Wan and
    Pathak with McAuley
  - Data (10%)
  - Methods (30%)
  - Experiments and results (30%)
  - Conclusion (5%)
  - Writing and formatting (5%)
- **Slides:** a .pptx committed to the repo.
- **Video, 5–15 min:** purpose, CRISP-DM walkthrough, alternatives and ablations, tuning, the
  deployed pipeline, and a live demo of the app.

---

## SHOULD DO (features suggested by the lectures)

1. **A frequent-pattern-mining recommender:** association rules with FP-Growth (via mlxtend)
   as another baseline. Then the lecture's "Solution 3": segment users first and mine rules
   *within each archetype* (Lecture 1, customer-recommendation slides). This also yields
   explanations of the form "players who own A and B also play C".
2. **Dimensionality-reduction story:** PCA explained variance of the embeddings, t-SNE vs.
   UMAP for visualization, PureSVD as the SVD baseline, and AA framed against PCA
   (convex-hull extremes vs. orthogonal directions).
3. **Outlier-detector comparison:** IsolationForest against LOF and ECOD (via PyOD or PyCaret's
   anomaly module), with their agreement and the downstream effect on nDCG. This is the AutoML
   touchpoint.
4. **Game-side features:** TF-IDF on tags, then truncated SVD to cluster games, which can feed
   archetype names.
5. **RAPIDS cuML:** UMAP or k-means on GPU against CPU timing in Colab. Optional, but it ties
   back to the k-means assignment.
6. **Real archetype names**, replacing "Archetype 1" and the other placeholders.

---

## Admin and risks to handle first

- **Make `cmpe255_archetype_rec` public.** It is private right now. Remove the `GITHUB_TOKEN`
  instructions from the README and the notebook afterwards. The upstream `archetype_rec` can
  stay private.
- **The same base serves CMPE 256.** Confirm with the instructor that reusing the base across
  two courses is allowed. Then state clearly in the README and report which parts existed
  before (data pipeline, LightGCN, AA solver, API) and which are new for 255. Turnitin is in
  use and the rubric stresses writing the project from scratch, so the new 255 work should make
  up the bulk of what gets graded. Cite the short-story repo as the source of the AA solver.
- **Proposal spreadsheet:** in the 2026 section 47 sheet, the team's row doesn't appear to show
  a project description or link. Check that it's filled in.
- **Group work:** so contributions are visible, each teammate commits their own part (see the
  team split below) on their own branches and opens PRs.

**Suggested order:** make the repo public → per-user evaluation and the cold-start fold-in →
EDA → tuning and ablations → plots → web app → cloud pipeline → docs → report, slides and video.

---

## Team split (4 members)

Section letters (§A–§I) refer to the MUST DO sections above. Each part owns its code, its
figures, its slice of the report and its segment of the video, so every member has a visible
piece to present.

### Part A: Data and methodology
Owner: ____

- §A: all CRISP-DM phase documents in `docs/crisp-dm/`, plus the KDD/SEMMA mapping table.
  Collect the artifacts other parts produce and link them from the right phase.
- §B: the EDA notebook (executed, outputs committed) and `docs/data_card.md`.
- §C: the cold-start split where whole users are held out, the missing-metadata imputation
  option with its drop-vs-impute ablation, and the written justification for the split.
- Should-do 3: the outlier-detector comparison (IsolationForest, LOF, ECOD).
- Should-do 4: game-side TF-IDF tag features and game clusters.
- **Report:** Abstract, Introduction, Related work, Data. **Video:** problem, CRISP-DM, data.

### Part B: Modeling and experiments
Owner: ____

- First, because Parts C and D depend on them:
  - change `evaluate()` to return per-user metrics, and
  - write the cold-start fold-in function (a new user's vector from chosen games' vectors,
    then archetype weights).
- §C: edge-dropout augmentation and configurable negative sampling (uniform vs.
  popularity-weighted).
- §D: the Optuna sweep logged to TensorBoard HParams, and every run in the ablation table.
- Should-do 1: the FP-Growth association-rule baseline and per-archetype rule mining.
- `docs/model_card.md` and `docs/design_choices.md` (the content for the app's design-choices
  page).
- **Report:** Methods (models, loss, tuning). **Video:** alternatives, tuning, ablations.

### Part C: Evaluation, visualization and archetypes (the 20% visualization grade)
Owner: ____

- §E: every plot in the list (training curves, model comparison with CIs, significance tests,
  per-user distributions, segment analysis, beyond-accuracy metrics, tuning and ablation charts,
  archetype plots, TensorBoard embedding projector, failure modes), written to `results/`.
- §D: the player-type method comparison (AA vs. k-means++, GMM, Ward, HDBSCAN) with
  silhouette, Davies–Bouldin, Calinski–Harabasz and the elbow.
- Should-do 2: the dimensionality-reduction story (PCA, t-SNE vs. UMAP, AA vs. PCA).
- Should-do 5 (optional): RAPIDS GPU vs. CPU timing.
- Should-do 6: real archetype names.
- **Report:** Experiments and results, Conclusion. **Video:** metrics and what they show.

### Part D: App, deployment and MLOps
Owner: ____

- §F: the web app with all its pages, and the new `POST /recommend` endpoint that wraps Part
  B's fold-in function. The design-choices page uses Part B's `design_choices.md`; the metrics
  page uses Part C's figures.
- §G: the SageMaker (or Vertex AI) pipeline, serving on App Runner or ECS, frontend hosting.
- §H: Dockerfile, docker-compose, Makefile, pinned dependencies, GitHub Actions CI, the
  architecture diagram, and the README's inputs/outputs/key-metrics section.
- Re-run `notebooks/colab_train.ipynb` and commit it with outputs.
- **Report:** Deployment part of Methods. **Video:** live demo of the app and the cloud
  pipeline.

### Shared by everyone
- Admin (repo owner): make the repo public, confirm reuse of the base with the instructor,
  check the proposal spreadsheet row.
- Report formatting, the slide deck (each part writes its own slides) and recording the video.
- Review each other's PRs.

### Handoffs to agree on early
| From | To | What | Why it matters |
|---|---|---|---|
| B | C | Per-user metrics output and a fixed `results/` file layout (CSV/JSON) | C can build plots on dev-sample runs while B's full sweeps are still running |
| B | D | Fold-in function signature | D builds the "build my library" page against it |
| A | B | Cold-start split and imputation config keys | B includes them in the ablations |
| B, C | D | `design_choices.md` and `results/` figures | D shows them in the app |
| All | A | Artifacts for each CRISP-DM phase | A links them in `docs/crisp-dm/` |

Parts C and D can start straight away on the synthetic and dev configs with the existing
code; nobody has to wait for full-data runs.
