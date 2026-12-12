"""Pipeline step 2: train LightGCN and fit the archetypes.

The only step that wants a GPU. SageMaker hands us the processed split in
SM_CHANNEL_PROCESSED and uploads whatever we leave in SM_MODEL_DIR as the model
artifact, which the evaluation step and the Lambda image both read.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archetyperec.config import load_config   # noqa: E402
from archetyperec.pipeline import train       # noqa: E402

PROCESSED = Path(os.environ.get("SM_CHANNEL_PROCESSED", "/opt/ml/input/data/processed"))
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))


def device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev.yaml")
    args, _ = ap.parse_known_args()

    chosen = device()
    print(f"[train] device: {chosen}")

    cfg = load_config(args.config, {
        "data.processed_dir": str(PROCESSED),
        "artifacts_dir": str(MODEL_DIR / "artifacts"),
        "tensorboard_dir": os.environ.get("SM_OUTPUT_TENSORBOARD", "/opt/ml/output/tensorboard"),
        "model.device": chosen,
    })

    result = train(cfg)
    print(f"[train] test nDCG@20 {result['test'].get('ndcg@20'):.4f}")

    # Flatten the run to the root of the model directory, so consumers can point at the
    # artifact without knowing the run's name.
    run = Path(result["run_dir"])
    for item in run.iterdir():
        target = MODEL_DIR / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    print(f"[train] wrote the run to {MODEL_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
