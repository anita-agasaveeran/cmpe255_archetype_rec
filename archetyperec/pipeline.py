"""End-to-end steps: prepare data, train + evaluate a model, fit archetypes, save the run."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .archetypes.profile import fit_archetypes
from .config import Config
from .data.clean import clean_interactions
from .data.dataset import InteractionData, load_processed, save_processed
from .data.split import split_per_user
from .eval.metrics import evaluate
from .models import EmbeddingRecommender, build_model
from .serving.artifacts import save_run


def prepare(cfg: Config, synthetic: bool = False) -> dict:
    """Raw files (or synthetic data) -> cleaned, split tables in ``cfg.data.processed_dir``."""
    if synthetic:
        from .data.synthetic import make_synthetic

        raw, items, _ = make_synthetic(seed=cfg.split.seed)
    else:
        from .data.steam import load_raw

        raw, items = load_raw(cfg.data.raw_dir)
    df, outliers, report = clean_interactions(raw, items, cfg.data, seed=cfg.split.seed)
    df = split_per_user(df, cfg.split.val_frac, cfg.split.test_frac, cfg.split.seed)
    report["split"] = {k: int(v) for k, v in df.split.value_counts().items()}
    save_processed(df, items, cfg.data.processed_dir)
    out = Path(cfg.data.processed_dir)
    if len(outliers):
        outliers.reset_index().to_parquet(out / "user_outlier_scores.parquet", index=False)
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    return report


def _block_tensorflow_import() -> None:
    """Make TensorBoard use its built-in TensorFlow stub instead of importing TensorFlow.

    ``tensorboard.compat.tf`` imports the real TensorFlow whenever it is installed
    (it is on Colab) unless a module named ``tensorboard.compat.notf`` can be imported.
    Loading TensorFlow next to PyTorch's CUDA runtime is unnecessary here (the stub
    writes event files fine) and on Colab it printed CUDA-driver errors and coincided
    with the runtime disconnecting during training.
    """
    import sys
    import types

    sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("tensorboard.compat.notf"))


def _tensorboard(cfg: Config):
    _block_tensorflow_import()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # tensorboard not installed: train without dashboards
        return None
    return SummaryWriter(log_dir=str(Path(cfg.tensorboard_dir) / cfg.run_name))


def train(cfg: Config, data: InteractionData | None = None, save: bool = True) -> dict:
    """Train ``cfg.model.name``, report validation and test metrics, and save the run."""
    data = data or load_processed(cfg.data.processed_dir)
    model = build_model(cfg.model)
    writer = _tensorboard(cfg)
    ks = cfg.eval.ks

    def val_eval(m):
        return evaluate(m, data.val, data.train, ks, cfg.eval.batch_users)

    def on_epoch(epoch, record):
        # One line per epoch so long runs (and their log files) show progress.
        parts = [f"epoch {epoch:3d}", f"loss {record['bpr_loss']:.4f}", f"{record['seconds']:.1f}s"]
        sel = f"val_{cfg.eval.select_metric}"
        if sel in record:
            parts.append(f"{sel} {record[sel]:.4f}")
        print(f"[{cfg.model.name}] " + " | ".join(parts), flush=True)
        if writer is None:
            return
        for key, value in record.items():
            if key != "epoch" and isinstance(value, (int, float)):
                writer.add_scalar(key.replace("val_", "val/").replace("bpr_loss", "train/bpr_loss"), value, epoch)

    t0 = time.time()
    model.fit(data.train, data.val, evaluate=val_eval, on_epoch=on_epoch, select_metric=cfg.eval.select_metric)
    train_seconds = time.time() - t0

    val_metrics = val_eval(model)
    test_metrics = evaluate(model, data.test, data.train + data.val, ks, cfg.eval.batch_users)
    results = {
        "run_name": cfg.run_name,
        "model": cfg.model.name,
        "train_seconds": round(train_seconds, 2),
        "device": str(getattr(model, "device", "cpu")),
        "n_users": data.n_users,
        "n_items": data.n_items,
        "val": val_metrics,
        "test": test_metrics,
        "history": getattr(model, "history", []),
    }
    report_path = Path(cfg.data.processed_dir) / "data_report.json"
    if report_path.exists():
        results["data_report"] = json.loads(report_path.read_text())

    archetypes = None
    if isinstance(model, EmbeddingRecommender) and cfg.archetypes.k > 0:
        archetypes = fit_archetypes(model.user_factors, model.item_factors, data.items, cfg.archetypes)
        results["archetypes"] = {"k": archetypes.k, "variance_explained": archetypes.variance_explained}

    if writer is not None:
        for key, value in test_metrics.items():
            writer.add_scalar(f"test/{key}", value, 0)
        writer.close()
    if save and isinstance(model, EmbeddingRecommender):
        save_run(cfg.run_dir, cfg, model, data, archetypes, results)
        results["run_dir"] = str(cfg.run_dir)
    elif save:
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        (cfg.run_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
        results["run_dir"] = str(cfg.run_dir)
    return results


def compare(cfg: Config, model_names: list[str]) -> pd.DataFrame:
    """Train several models on the same split and write a test-metric table."""
    data = load_processed(cfg.data.processed_dir)
    rows = []
    for name in model_names:
        run_cfg = replace(cfg, run_name=f"{cfg.run_name}_{name}", model=replace(cfg.model, name=name))
        res = train(run_cfg, data=data)
        rows.append({"model": name, "train_seconds": res["train_seconds"], **res["test"]})
    table = pd.DataFrame(rows)
    out = Path(cfg.artifacts_dir) / f"{cfg.run_name}_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return table
