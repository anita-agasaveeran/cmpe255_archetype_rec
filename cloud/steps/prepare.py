"""Pipeline step 1: download the Steam data and build the processed split.

Runs on CPU. Everything it writes under /opt/ml/processing/processed is uploaded to S3
by SageMaker, so the training and evaluation steps read the same split and no model is
ever compared against data another model did not see.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archetyperec.config import load_config          # noqa: E402
from archetyperec.pipeline import download, prepare  # noqa: E402

OUT = Path("/opt/ml/processing/processed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config, {"data.processed_dir": str(OUT)})
    OUT.mkdir(parents=True, exist_ok=True)

    download(cfg)
    report = prepare(cfg)

    print(f"[prepare] {report['k_core']['users']:,} players, "
          f"{report['k_core']['items']:,} games, "
          f"{report['k_core']['interactions']:,} interactions")
    print(f"[prepare] {report['outliers_removed']:,} flagged accounts removed")

    # The config travels with the data: the next steps must not re-read a file that
    # might have changed in the repository since this run started.
    shutil.copy(args.config, OUT / "config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
