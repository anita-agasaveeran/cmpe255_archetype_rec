# AWS deployment: what is running, and the evidence

Account 656009294265, region `us-west-2`. This page records what ArchetypeRec runs on
AWS, with console and CLI evidence, and states plainly what was not executed.

## Live endpoints

| | |
|---|---|
| Web app | https://archetyperec-site.amplify.app |
| REST API | https://otanf4opyfd5bzbnggvy4eoxg40vjfit.lambda-url.us-west-2.on.aws |

```
$ curl .../health
{"status":"ok","users":56391,"items":4800,"archetypes":6}

$ curl .../model
final_default_s0, lightgcn, test nDCG@20 0.3295
```

The counts and the test score match the training run and
`artifacts/final_lightgcn/metrics.json`, so the service is serving the model the report
describes, not a stale or placeholder run.

## Services in use

| Service | Role |
|---|---|
| AWS Lambda (container, function URL) | FastAPI inference, public HTTPS, scales to zero |
| Amazon ECR | serving image, 367 MB compressed |
| Amazon S3 | processed split, run artifacts, TensorBoard logs |
| AWS Amplify | static React site |
| Amazon SageMaker Pipelines | training, evaluation and a quality gate (see below) |
| GitHub Actions | tests and a full synthetic pipeline on every pull request |

A SageMaker serverless endpoint was tried first and dropped: it requires SigV4-signed
requests, which a static single-page app cannot produce without putting credentials in
the browser. A Lambda function URL is public HTTPS, needs no signing, and costs nothing
when idle.

## Production hosting: AWS Amplify

![Amplify app](img/aws/amplify_app.png)

![Amplify deployment](img/aws/amplify_deployment.png)

## Training pipeline: Amazon SageMaker

The pipeline is defined in [`cloud/pipeline.py`](../cloud/pipeline.py) with five stages:
prepare, train, evaluate, a condition step, and model registration. The condition reads
test nDCG@20 for every model from the evaluation step and registers the trained model
only when LightGCN beats item-kNN on the same split, so a run that completes without
learning anything registers nothing.

It is registered in AWS and `Active`, with the stored definition showing all its steps:

![SageMaker pipeline](img/aws/sagemaker_pipeline.png)

`Register` does not appear as a top-level step because it is nested inside the
condition's if-branch: registration exists only on the path where the gate passes.

## What did not execute, and why

The pipeline has never run on AWS. Every job is refused at creation because the
account's SageMaker instance quota is zero for every instance type, which is the default
for a new AWS account:

![SageMaker quota error](img/aws/sagemaker_quota_error.png)

Service Quotas increase requests were filed for `ml.m5.xlarge` processing
(`L-0307F515`) and training (`L-CCE2AFA6`); both were pending at submission.

The results in this report were therefore produced by running the same stages outside
the pipeline. The served run, `final_default_s0`, records `device: mps` and 2,348
seconds of training: it was trained on local Apple Silicon hardware in Part B and handed
over as a run folder. The pipeline is a tested, reproducible definition — exercised end
to end on synthetic data in CI for every pull request — not a record of cloud training
runs.

## Cost

Everything deployed sits inside the AWS free tier. Lambda scales to zero, so the service
costs nothing between visitors. SageMaker training was never billed, because the quota
blocked it.
