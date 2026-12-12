# Cloud pipeline and deployment (Part D)

Training runs on SageMaker; inference runs on Lambda; the React app is hosted on Amplify.
All three stay inside the AWS free tier at this project's scale.

```
                  SageMaker Pipeline
  prepare ──▶ train (GPU) ──▶ evaluate ──▶ [LightGCN > item-kNN?] ──▶ Model Registry
     │             │              │                                        │
     └─────────────┴──────────────┴──▶  S3  ◀───────────────────────────────┘
                                         │
                            Lambda container (function URL)
                                         │
                              Amplify ──▶ React app
```

## Why these services

**Lambda, not a SageMaker endpoint.** A SageMaker endpoint requires SigV4-signed
requests. A static React site cannot sign one without shipping AWS credentials to the
browser, so the app would need a proxy anyway. A Lambda function URL is public HTTPS,
scales to zero, and is covered by the always-free tier. Serving is NumPy arithmetic, so
the image carries no PyTorch and cold starts stay short.

**GPU only for training.** One LightGCN run is about 40 minutes on an `ml.g4dn.xlarge`,
roughly $0.50. Everything else runs on CPU instances inside the free tier.

## The gate

`evaluate.py` writes `evaluation.json` with `margin` = LightGCN's test nDCG@20 minus
item-kNN's. The pipeline registers the model only when that is positive, so a run that
completes but learns nothing never reaches the registry.

It compares against item-kNN rather than the best model on purpose. EASE scores higher
than LightGCN (0.354 against 0.330) and always will. LightGCN is served for what EASE
cannot do: give every player a vector, which archetypes, remixes and new-visitor
recommendations all require. Gating on "beats everything" would fail every run for a
reason that is not a defect.

## Running it

Once, locally:

```bash
pip install -r cloud/requirements.txt
aws configure                       # region: pick one and stay in it
aws s3 mb s3://<bucket>
```

Create or update the pipeline, then start a run:

```bash
python -m cloud.pipeline --role <role-arn> --bucket <bucket> --config configs/dev.yaml --start
```

Add `--cpu` to train on `ml.m5.xlarge` instead of a GPU. Progress is in the SageMaker
console under Pipelines, and TensorBoard logs land in `s3://<bucket>/archetyperec/tensorboard`.

The execution role needs `AmazonSageMakerFullAccess` and read/write on the bucket.

## Deploying inference

```bash
aws ecr create-repository --repository-name archetyperec
docker build -f cloud/Dockerfile.lambda -t archetyperec:lambda .
# tag and push to ECR, then create the function from the image with:
#   MODEL_S3_URI = s3://<bucket>/archetyperec/model/   (or .../model.tar.gz)
#   memory 2048 MB, timeout 30 s, ephemeral storage 1024 MB
# finally: Configuration -> Function URL -> auth NONE, CORS allow your Amplify origin
```

Point the frontend at it:

```bash
echo "VITE_API_BASE=https://<id>.lambda-url.<region>.on.aws" > frontend/.env.production
```

## Cost

| Step | Instance | Typical | Cost |
|---|---|---|---|
| prepare | ml.m5.xlarge | 10 min | free tier |
| train | ml.g4dn.xlarge | 40 min | ~$0.50 |
| evaluate | ml.m5.xlarge | 5 min | free tier |
| inference | Lambda | per request | always free |
| hosting | Amplify | — | free 12 months |

Set a zero-spend budget alert before the first run. A forgotten real-time endpoint is the
one thing that empties a credit balance quickly; nothing here provisions one.
