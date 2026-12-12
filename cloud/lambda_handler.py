"""Public inference for the web app, on AWS Lambda.

A SageMaker endpoint needs SigV4-signed requests, which a static React site cannot make
without shipping credentials to the browser. A Lambda function URL is public HTTPS, sets
its own CORS headers, costs nothing when idle, and stays inside the always-free tier at
this project's traffic.

Inference is a dot product against saved NumPy arrays, so no PyTorch is installed here.
The run is pulled from S3 on the first request of a cold container and reused afterwards.

Environment:
    MODEL_S3_URI   s3://bucket/prefix/   (a folder, or a model.tar.gz)
    ALLOW_ORIGIN   CORS origin, default "*"
"""
from __future__ import annotations

import os
import tarfile
from pathlib import Path

import boto3
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum

from archetyperec.serving.api import create_app

LOCAL = Path("/tmp/run")


def fetch_run() -> Path:
    """Copy the saved run out of S3 once per container."""
    if LOCAL.exists():
        return LOCAL

    uri = os.environ["MODEL_S3_URI"]
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3")
    LOCAL.mkdir(parents=True, exist_ok=True)

    if key.endswith(".tar.gz"):
        tarball = Path("/tmp/model.tar.gz")
        s3.download_file(bucket, key, str(tarball))
        with tarfile.open(tarball) as tar:
            tar.extractall(LOCAL)
        tarball.unlink()
    else:
        prefix = key.rstrip("/") + "/"
        pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for page in pages:
            for obj in page.get("Contents", []):
                rel = obj["Key"][len(prefix):]
                if not rel:
                    continue
                dest = LOCAL / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, obj["Key"], str(dest))

    # A run saved by the pipeline may sit one level down.
    if not (LOCAL / "embeddings.npz").exists():
        for child in LOCAL.iterdir():
            if child.is_dir() and (child / "embeddings.npz").exists():
                return child
    return LOCAL


app = create_app(str(fetch_run()))
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.environ.get("ALLOW_ORIGIN", "*")],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

handler = Mangum(app, lifespan="off")
