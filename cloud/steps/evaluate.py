"""Pipeline step 3: score every model on one split and write the gate's report.

Writes ``evaluation.json`` with a ``margin`` field: LightGCN's test nDCG@20 minus
item-kNN's. The pipeline's condition step reads that field and registers the model only
when it is positive. ``results.csv`` carries the full table for Part C's figures.

EASE is not run here. It scores above LightGCN by construction and is not the served
model, so including it in the gate would fail every run for a reason that is not a fault.
Pass --with-ease to measure it anyway; it takes about a second and does not affect the gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archetyperec.config import load_config    # noqa: E402
from archetyperec.pipeline import compare      # noqa: E402

PROCESSED = Path("/opt/ml/processing/processed")
MODEL_IN = Path("/opt/ml/processing/model")
EVAL_OUT = Path("/opt/ml/processing/evaluation")
RESULTS_OUT = Path("/opt/ml/processing/results")

GATE_MODEL = "lightgcn"
BASELINE = "itemknn"
METRIC = "ndcg@20"


def unpack_model() -> None:
    """SageMaker passes the training artifact as model.tar.gz."""
    tarball = MODEL_IN / "model.tar.gz"
    if tarball.exists():
        with tarfile.open(tarball) as tar:
            tar.extractall(MODEL_IN)
        print(f"[evaluate] unpacked {tarball}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev.yaml")
    ap.add_argument("--with-ease", action="store_true")
    args = ap.parse_args()

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.mkdir(parents=True, exist_ok=True)
    unpack_model()

    models = ["popularity", BASELINE, "svd", GATE_MODEL]
    if args.with_ease:
        models.insert(2, "ease")

    cfg = load_config(args.config, {
        "data.processed_dir": str(PROCESSED),
        "artifacts_dir": str(RESULTS_OUT / "artifacts"),
        "results_dir": str(RESULTS_OUT),
    })
    table = compare(cfg, models=models)

    scores = {name: float(row["test"][METRIC]) for name, row in table.items()}
    margin = scores[GATE_MODEL] - scores[BASELINE]

    report = {
        "metric": METRIC,
        "scores": scores,
        "gate_model": GATE_MODEL,
        "baseline": BASELINE,
        "margin": margin,
        "passed": margin > 0,
    }
    (EVAL_OUT / "evaluation.json").write_text(json.dumps(report, indent=2))

    with (RESULTS_OUT / "results.csv").open("w") as fh:
        fh.write(f"model,{METRIC}\n")
        for name, value in sorted(scores.items(), key=lambda kv: -kv[1]):
            fh.write(f"{name},{value:.6f}\n")

    for name, value in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"[evaluate] {name:12s} {METRIC} {value:.4f}")
    verdict = "passes" if margin > 0 else "FAILS"
    print(f"[evaluate] margin over {BASELINE}: {margin:+.4f} -> {verdict} the gate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
