# Deployment (serving, containers, CI, cloud)

*Part D's section of the report. The models and their evaluation are described in Methods
and Experiments (Part B); the data and its preparation in the Data section (Part A). This
section covers how a trained model becomes a running service: what is served, how it is
packaged and tested, and how training and inference are run in the cloud. It is CRISP-DM
phase 6, and the plan it implements is in `docs/crisp-dm/06_deployment.md`.*

## What deployment has to satisfy

Three requirements shaped every choice below.

First, the interface must work for a visitor who is not in the dataset. A grader opening
the application has no player ID. The new-player fold-in described in Methods makes this
possible, and the deployment exposes it as a single endpoint.

Second, explanations must survive the trip to production. The additive decomposition
(average player, plus one term per archetype, plus a residual) is the project's central
claim, so the served API returns the decomposition itself rather than a rendering of it,
and the deployment is verified by checking that the parts still sum to the score.

Third, the system has to run at no cost. This is a course project with a credit allowance,
not a funded service, so the architecture was chosen for what it costs when idle.

## The serving artifact

Training exports a run folder and nothing else. It holds `embeddings.npz`, `ids.npz`,
`seen.npz`, `archetypes.npz`, `archetypes.json`, `items.parquet`, `config.yaml` and
`metrics.json`: eight files, 34 MB in total, with no PyTorch checkpoint. Every endpoint is
a dot product, an argpartition, or a lookup against those arrays.

This has a consequence that is easy to lose by accident. `archetyperec.serving.api` never
imports PyTorch, because the LightGCN import sits inside `build_model` rather than at the
top of `models/__init__.py`. Nothing in the language enforces that, and moving the import
upward is a one-line change that any later contributor might make for tidiness. It would
add roughly 2 GB to the deployed image. `tests/test_serving_footprint.py` therefore imports
the API in a subprocess with a `sys.meta_path` hook that raises on any attempt to import
`torch`, and separately confirms that `build_model` still constructs a LightGCN. The
property is a test, not a comment.

## REST API

The API is FastAPI, started with `python -m archetyperec serve --run-dir <run>`.

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | status and loaded player, game and archetype counts |
| GET | `/model` | run name, model and test metrics |
| GET | `/archetypes` | every archetype with its top games and distinguishing tags |
| GET | `/users/{id}/recommendations` | top unseen games; `explain=true` adds the score decomposition |
| GET | `/users/{id}/archetypes` | that player's archetype weights |
| POST | `/users/{id}/remix` | re-ranked games for a chosen weight vector |
| POST | `/recommend` | recommendations for a visitor not in the dataset, from a list of games |
| GET | `/items/{id}/similar` | nearest games by vector |

`POST /recommend` is the new-visitor path. It takes `item_ids`, an optional `weights`
vector for the remix sliders, `k`, and `explain`; it folds the visitor in using Part B's
function and then behaves like any other player. Duplicate IDs are ignored. Unknown IDs
produce a 404 that names them, rather than a silent partial result, so the interface can
tell the visitor which of their games are outside the catalogue. An empty list produces a
422. Seven tests in `tests/test_api_recommend.py` fix this contract, including one that
asserts the explanation terms still reconstruct the score.

## Web application

The frontend is a Vite, React and TypeScript single-page application with four views:
*Recommend*, where a visitor builds a library from the catalogue and receives explained
recommendations with live remix sliders; *Explore*, which shows each archetype with its
share of players, distinguishing tags and representative games; *Metrics*, which reads the
served model's own numbers; and *About*, which renders the design-choice and CRISP-DM
documents from the repository.

One archetype keeps one colour across the whole interface: in the profile bars, on the
slider thumbs, and in the explanation rows under each recommendation. A recommendation is
therefore traceable by eye from the score bar back to the archetype that produced it,
which is the point of the decomposition.

The client treats a cold backend as an expected state rather than an error, retrying
`/health` with exponential backoff and showing a waking indicator, because a Lambda that
scales to zero is unreachable for ten to twenty seconds after idling.

## Containers and local reproduction

A `Makefile` wraps the pipeline: `make synthetic` runs the whole thing on generated data in
about a minute with no download, and `make data train compare serve` runs it for real. A
`Dockerfile` builds a CPU-only image that runs as a non-root user with a healthcheck on
`/health`, and `docker-compose.yml` mounts a run folder read-only so the same image serves
any run without being rebuilt.

## Continuous integration

GitHub Actions runs three jobs. `test` runs the suite on a CPU-only PyTorch wheel.
`pipeline` runs the full chain end to end on synthetic data — prepare, compare, serve, then
query `/health`, `/model` and `/archetypes` over HTTP — so a change that breaks training,
serialisation or the API fails on the pull request rather than after the merge. `image`
builds the serving container, and is gated to pushes on `main`.

Testing the chain matters more here than the unit tests do. The failure this project is
most exposed to is a run folder that trains correctly but cannot be loaded back, and no
unit test covers that boundary.

## Cloud training pipeline

Training runs as a SageMaker pipeline of five steps: prepare, train, evaluate, a condition,
and model registration. Prepare and evaluate run on `ml.m5.xlarge`; training runs on
`ml.g4dn.xlarge`. The configuration file, instance types and the gate threshold are
pipeline parameters, so the same definition runs on the development sample or the full
dataset without editing.

The condition step is the part worth describing. The evaluation step writes
`evaluation.json` containing a margin, defined as the test nDCG@20 of LightGCN minus that
of item-kNN on the same split. A `ConditionGreaterThan` on that margin controls
registration, so a run that trains to completion but does not beat the nearest-neighbour
baseline registers nothing. The threshold is item-kNN rather than popularity because
popularity is too low a bar to catch a quietly broken training run, and it is not EASE,
for the reason given below.

### What was and was not executed

The pipeline definition is complete and version-controlled, and the same five stages run
end to end on synthetic data in continuous integration for every pull request, which is
what establishes that the chain works. It has also been submitted to SageMaker. It did not
execute there: every processing and training step was refused at job creation because the
account's SageMaker instance quotas are zero.

```
ClientError: Failed to invoke sagemaker:CreateProcessingJob.
The account-level service limit 'ml.m5.xlarge for processing job usage'
is 0 Instances, with current utilization of 0 Instances and a request
delta of 1 Instances.
```

New AWS accounts receive no SageMaker instance allowance by default, for CPU as well as
GPU types, and raising it requires a Service Quotas request with an approval time outside
this project's schedule. A request has been filed.

The results reported elsewhere in this work were therefore produced by running the same
stages outside the pipeline. The served run, `final_default_s0`, records `device: mps`
and 2,348 seconds of training: it was trained on Apple Silicon hardware and handed over
as a run folder, not produced by SageMaker. The distinction matters: the pipeline is a
tested artifact and a reproducible definition, not a record of cloud training runs.

## Model selection at deployment time

EASE outranks LightGCN on this dataset. Over three seeds on the full data (56,391 players):

| Model | test nDCG@20 | Coverage@20 |
|---|---|---|
| EASE | 0.3536 ± 0.0012 | 0.2689 |
| LightGCN (tuned) | 0.3301 ± 0.0006 | 0.3632 |
| LightGCN (untuned) | 0.3192 ± 0.0012 | 0.5260 |
| item-kNN (tuned) | 0.2904 ± 0.0013 | 0.1870 |
| PureSVD (tuned) | 0.2760 ± 0.0008 | 0.0293 |
| Popularity | 0.2503 ± 0.0008 | 0.0143 |

LightGCN is nonetheless the deployed model. EASE is an item-item matrix with no player
representation, and archetypes, remixing, player profiles and fold-in all require a vector
per player. Deploying EASE would raise nDCG@20 by 0.024 and remove every feature the
interface is built around. The gap is the measurable price of an explainable system, and
stating it is more useful than omitting the stronger baseline.

## Cloud inference

Inference runs as a container on AWS Lambda behind a function URL. The first design used a
SageMaker serverless endpoint and was abandoned: such an endpoint requires SigV4-signed
requests, which a static single-page application cannot produce without embedding
credentials in the browser. A Lambda function URL is public HTTPS, needs no signing, costs
nothing when idle, and stays inside the free tier at this volume.

The handler fetches the run folder from S3 into `/tmp` once per container, wraps the
FastAPI application with CORS middleware, and adapts it with Mangum. The image is 367 MB
compressed in ECR, under the 500 MB that the free tier covers; the serving requirements
exclude scikit-learn, which the serving path does not use.

The architecture is shown below.

![ArchetypeRec deployment architecture](../img/architecture.svg)

**Figure D.1.** Deployment architecture: offline training on SageMaker with a quality gate,
artifacts in S3 and ECR, online serving through Lambda and Amplify.

## Verification of the deployed system

The deployed service was checked against the live function URL rather than locally.
`/health` reports 56,391 players, 4,800 games and 6 archetypes, matching the training run.
`/model` reports `final_default_s0` with a test nDCG@20 of 0.3295, matching
`artifacts/final_lightgcn/metrics.json`.

The explanation check is the one that matters. A `POST /recommend` with a two-game library
and `explain=true` returned a top recommendation scoring 141.382416, against a sum of parts
— average player, six archetype contributions, residual — of 141.382394. The difference is
2.2 × 10⁻⁵, which is float32 accumulation and not a modelling gap. The additive
decomposition therefore holds in production, not only in the notebook.

## Monitoring and retraining

`/health` is the liveness check and reports loaded counts rather than a bare status, so a
container that starts with a truncated or missing run folder fails the check instead of
serving empty recommendations. Quality is tracked offline by re-running the comparison:
coverage@20 and the popularity share of recommended games detect drift toward the head of
the catalogue, which is the failure mode this model is most prone to. Retraining is
triggered by catalogue growth or by validation nDCG@20 falling to the gate threshold, and
is a re-run of the same pipeline; the gate makes a bad retrain fail closed, leaving the
previous registered model in place.

## Cost

| Step | Instance | Typical duration | Cost |
|---|---|---|---|
| prepare | ml.m5.xlarge | 10 min | free tier |
| train | ml.g4dn.xlarge | 40 min | ~$0.50 |
| evaluate | ml.m5.xlarge | 5 min | free tier |
| inference | Lambda | per request | free at this volume |
| hosting | Amplify | — | free for 12 months |

## Limitations

The service runs in one region with no redundancy. The function URL is unauthenticated,
which is appropriate for a public demonstration and not for anything else. Cold starts of
ten to twenty seconds are visible to a first visitor. Model registration is gated
automatically but approval and promotion remain manual, and no scheduled retraining is
wired up: the trigger described above is a documented procedure, not an automated one.
The SageMaker pipeline has never completed a run on AWS, for the quota reason given
above, so its stages are verified on synthetic data rather than against a cloud
execution. Finally, the archetype labels shown in the interface are editorial, derived
from each archetype's distinguishing tags and representative games; they are a reading
of the clusters, not an output of the model.
