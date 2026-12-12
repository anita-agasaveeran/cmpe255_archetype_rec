"""End-to-end steps: prepare data, train + evaluate a model, fit archetypes, save the run."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import copy

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .archetypes import aa
from .archetypes.profile import ArchetypeModel, fit_archetypes, summarize
from .config import Config, load_config
from .data.clean import clean_interactions
from .data.dataset import InteractionData, load_processed, save_processed
from .data.split import split_per_user
from .eval.metrics import evaluate, evaluate_per_user
from .models import EmbeddingRecommender, build_model
from .models.baselines import ItemKNN, Popularity
from .models.fold_in import FoldInRecommender
from .serving.artifacts import ServingModel, save_archetypes, save_run


def prepare(cfg: Config, synthetic: bool = False) -> dict:
    """Raw files (or synthetic data) -> cleaned, split tables in ``cfg.data.processed_dir``."""
    if synthetic:
        from .data.synthetic import make_synthetic

        raw, items, _ = make_synthetic(seed=cfg.split.seed)
    else:
        from .data.steam import load_raw

        raw, items = load_raw(cfg.data.raw_dir)
    df, outliers, report = clean_interactions(raw, items, cfg.data, seed=cfg.split.seed)
    if cfg.data.impute_missing_metadata:
        from .data.impute import impute_missing_metadata

        items, imp_stats = impute_missing_metadata(
            df, items, k_neighbors=cfg.data.impute_k_neighbors
        )
        report["metadata_imputation"] = imp_stats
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


def load_split(cfg: Config) -> InteractionData:
    """The prepared data for ``train``/``compare``: the split saved by ``prepare``, or with
    ``split.cold_user_frac > 0`` the cold-start split, which leaves those players out."""
    if cfg.split.cold_user_frac > 0:
        data = load_processed(cfg.data.processed_dir, cfg.split)
        print(f"cold-start split: {len(data.cold.user_ids)} players held out of training "
              f"({cfg.split.cold_user_frac:.0%}), {len(data.user_ids)} train", flush=True)
        return data
    return load_processed(cfg.data.processed_dir)


def check_segment_run(cfg: Config) -> None:
    """Per-archetype association rules need a run trained on the same data and split.

    Archetypes from a run trained on another split would carry this split's test games
    into the segments (leakage), so a mismatch is refused.
    """
    if cfg.model.name != "assoc" or not cfg.model.assoc_segment_run:
        return
    run_dir = Path(cfg.model.assoc_segment_run.format(seed=cfg.model.seed))
    if not (run_dir / "config.yaml").exists():
        raise ValueError(f"assoc_segment_run {run_dir} is not a run folder (no config.yaml)")
    run = load_config(run_dir / "config.yaml")
    mine = (Path(cfg.data.processed_dir).resolve(), cfg.split.seed, cfg.split.val_frac, cfg.split.test_frac,
            cfg.split.cold_user_frac)
    theirs = (Path(run.data.processed_dir).resolve(), run.split.seed, run.split.val_frac, run.split.test_frac,
              run.split.cold_user_frac)
    if mine != theirs:
        raise ValueError(f"assoc_segment_run {run_dir} was trained on {theirs}, this run uses {mine}: "
                         "the segments would leak test games")


def train(cfg: Config, data: InteractionData | None = None, save: bool = True) -> dict:
    """Train ``cfg.model.name``, report validation and test metrics, and save the run."""
    check_segment_run(cfg)
    data = data or load_split(cfg)
    model = build_model(cfg.model)
    writer = _tensorboard(cfg)
    ks = cfg.eval.ks

    def val_eval(m):
        return evaluate(m, data.val, data.train, ks, cfg.eval.batch_users)

    def on_epoch(epoch, record):
        # One line per epoch so long runs (and their log files) show progress.
        loss_key = next(k for k in record if k.endswith("_loss"))  # bpr_loss or bce_loss
        parts = [f"epoch {epoch:3d}", f"{loss_key[:-5]} {record[loss_key]:.4f}", f"{record['seconds']:.1f}s"]
        sel = f"val_{cfg.eval.select_metric}"
        if sel in record:
            parts.append(f"{sel} {record[sel]:.4f}")
        print(f"[{cfg.model.name}] " + " | ".join(parts), flush=True)
        if writer is None:
            return
        for key, value in record.items():
            if key != "epoch" and isinstance(value, (int, float)):
                name = f"train/{key}" if key.endswith("_loss") else key.replace("val_", "val/")
                writer.add_scalar(name, value, epoch)

    t0 = time.time()
    model.fit(data.train, data.val, evaluate=val_eval, on_epoch=on_epoch, select_metric=cfg.eval.select_metric)
    train_seconds = time.time() - t0

    val_metrics = val_eval(model)
    test_metrics, per_user = evaluate_per_user(model, data.test, data.train + data.val, ks, cfg.eval.batch_users)
    per_user.insert(1, "user_id", data.user_ids[per_user.user_index.to_numpy()].astype(str))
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
    if save and isinstance(getattr(model, "rules", None), pd.DataFrame):
        save_rules(cfg.run_dir / "rules.parquet", model.rules, data)
    if save:
        write_results(cfg, results, per_user)
    return results


def save_rules(path: Path, rules: pd.DataFrame, data: InteractionData) -> None:
    """Association rules with game ids and titles instead of column indices."""
    ids = data.item_ids.astype(str)
    titles = dict(zip(data.items.item_id.astype(str), data.items.title)) if "title" in data.items else {}
    out = rules.copy()
    out["antecedent_ids"] = [[ids[i] for i in a] for a in out.antecedent]
    out["consequent_id"] = [ids[c] for c in out.consequent]
    out["antecedent_titles"] = [[titles.get(i, i) for i in a] for a in out.antecedent_ids]
    out["consequent_title"] = [titles.get(c, c) for c in out.consequent_id]
    out["antecedent"] = out.antecedent.map(list)
    out.to_parquet(path, index=False)


# Settings that only say where files go; left out of runs.csv.
_PATH_KEYS = {"artifacts_dir", "tensorboard_dir", "results_dir", "data.raw_dir"}


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        elif name not in _PATH_KEYS:
            out[name] = str(value) if isinstance(value, (list, tuple)) else value
    return out


def run_row(cfg: Config, results: dict) -> dict:
    """One ``runs.csv`` row: what was trained (every setting), how long it took, and how it scored."""
    history = results.get("history") or []
    sel = f"val_{cfg.eval.select_metric}"
    evaluated = [h for h in history if sel in h]
    best = max(evaluated, key=lambda h: h[sel]) if evaluated else None
    row = {
        "run_name": cfg.run_name,
        "model": results["model"],
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": results.get("device"),
        "train_seconds": results["train_seconds"],
        "epochs_run": len(history) or None,
        "best_epoch": best["epoch"] if best else None,
        "n_users": results["n_users"],
        "n_items": results["n_items"],
        **_flatten(cfg.to_dict()),
        **{f"val_{k}": v for k, v in results["val"].items()},
        **{f"test_{k}": v for k, v in results["test"].items()},
    }
    if "archetypes" in results:
        row["archetypes_variance_explained"] = results["archetypes"]["variance_explained"]
    return row


def write_results(cfg: Config, results: dict, per_user: pd.DataFrame) -> None:
    """Write a run's evaluation output in two places.

    In the run folder: ``per_user_test.parquet`` and (for iterative models) ``history.csv``.
    In ``cfg.results_dir``, shared by every run: ``per_user/<run>.parquet``,
    ``history/<run>.csv`` and one row in ``runs.csv`` (rerunning a run name replaces its row).
    """
    results_dir = Path(cfg.results_dir)
    history = pd.DataFrame(results.get("history") or [])
    targets = [(cfg.run_dir / "per_user_test.parquet", cfg.run_dir / "history.csv"),
               (results_dir / "per_user" / f"{cfg.run_name}.parquet",
                results_dir / "history" / f"{cfg.run_name}.csv")]
    for per_user_path, history_path in targets:
        per_user_path.parent.mkdir(parents=True, exist_ok=True)
        per_user.to_parquet(per_user_path, index=False)
        if len(history):
            history_path.parent.mkdir(parents=True, exist_ok=True)
            history.to_csv(history_path, index=False)
        else:  # a rerun of this name with a non-iterative model: drop the old curve
            history_path.unlink(missing_ok=True)

    runs_path = results_dir / "runs.csv"
    table = pd.DataFrame([run_row(cfg, results)])
    if runs_path.exists():
        old = pd.read_csv(runs_path)
        table = pd.concat([old[old.run_name != cfg.run_name], table], ignore_index=True)
    table.to_csv(runs_path, index=False)


def compare(cfg: Config, model_names: list[str]) -> pd.DataFrame:
    """Train several models on the same split and write a test-metric table."""
    data = load_split(cfg)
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


def _print_archetypes(model: ArchetypeModel, summary: dict) -> None:
    pair = ""
    if summary["closest_pair"]:
        pair = (f" | closest pair {summary['closest_pair']}: score corr {summary['max_score_corr']:.2f},"
                f" top-game overlap {summary['max_top_overlap']:.0%}")
    print(f"\nK={model.k}: variance explained {summary['variance_explained']:.3f} | leads for"
          f" {summary['min_share']:.1%}-{summary['max_share']:.1%} of users{pair} | {summary['seconds']:.0f}s",
          flush=True)
    for d in model.descriptions:
        tags = ", ".join(f"{t['tag']} x{t['lift']}" for t in d["top_tags"][:4])
        games = "; ".join(t["title"] for t in d["top_items"][:4])
        print(f"  {d['archetype'] + 1} ({d['share_dominant']:.1%})  {tags}  |  {games}", flush=True)


def refit_archetypes(run_dir: str | Path, ks: list[int], overrides: dict | None = None,
                     save: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Fit archetypes again from a run's saved vectors, for one or more K, without retraining.

    Each K is written to ``<run>/archetype_sweep/k<K>.npz|json`` and one row per K to
    ``archetype_sweep/summary.csv``; the run itself is unchanged. With ``save`` (one K only)
    that fit replaces the run's archetypes, which the API then serves. The archetypes it
    replaces are kept once as ``archetype_sweep/backup_k<K>.*``.
    """
    run_dir = Path(run_dir)
    overrides = overrides or {}
    bad = [key for key in overrides if not key.startswith("archetypes.")]
    if bad:
        raise ValueError(f"only archetypes.* settings can change without retraining, got {bad}")
    if save and len(ks) != 1:
        raise ValueError("save needs exactly one K")
    if not (run_dir / "embeddings.npz").exists():
        raise ValueError(f"{run_dir} has no embeddings.npz: pass the folder of an svd or lightgcn run")
    cfg = load_config(run_dir / "config.yaml", overrides)
    emb = np.load(run_dir / "embeddings.npz")
    user_factors, item_factors = emb["user_factors"], emb["item_factors"]
    items = pd.read_parquet(run_dir / "items.parquet")
    sweep_dir = run_dir / "archetype_sweep"

    rows, model, acfg = [], None, cfg.archetypes
    if verbose:  # settings come from the run's config.yaml, so an old run keeps its old settings
        a = cfg.archetypes
        print(f"{len(user_factors)} users; settings from {run_dir / 'config.yaml'}: center={a.center}, "
              f"n_iter={a.n_iter}, restarts={a.restarts}, fit_max_users={a.fit_max_users}, init={a.init}, "
              f"trim={a.trim}", flush=True)
    for k in ks:
        acfg = replace(cfg.archetypes, k=int(k))
        t0 = time.time()
        model = fit_archetypes(user_factors, item_factors, items, acfg)
        summary = {**summarize(model, item_factors, acfg.top_items), "seconds": round(time.time() - t0, 1)}
        save_archetypes(sweep_dir, model, stem=f"k{model.k}")
        rows.append(summary)
        if verbose:
            _print_archetypes(model, summary)

    table = pd.DataFrame(rows)
    summary_path = sweep_dir / "summary.csv"
    if summary_path.exists():  # keep earlier K values, replacing any that were refitted now
        old = pd.read_csv(summary_path)
        table = pd.concat([old[~old.k.isin(table.k)], table]).sort_values("k")
    table.to_csv(summary_path, index=False)

    if save:
        current = run_dir / "archetypes.npz"
        if current.exists():
            old_k = np.load(current)["A"].shape[0]
            for ext in ("npz", "json"):
                backup = sweep_dir / f"backup_k{old_k}.{ext}"
                if not backup.exists() and (run_dir / f"archetypes.{ext}").exists():
                    shutil.copy2(run_dir / f"archetypes.{ext}", backup)
        save_archetypes(run_dir, model)
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        metrics["archetypes"] = {"k": model.k, "variance_explained": model.variance_explained,
                                 "refit": rows[0]}
        metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
        replace(cfg, archetypes=acfg).save(run_dir / "config.yaml")
        if verbose:
            print(f"\nsaved K={model.k} as the archetypes of {run_dir}", flush=True)
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# New-user fold-in evaluation
# --------------------------------------------------------------------------- #
class _FixedVectors(EmbeddingRecommender):
    name = "learned"

    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray):
        self.user_factors, self.item_factors = user_factors, item_factors

    def fit(self, train, val=None, **kwargs):
        return self


def keep_at_most(m: sp.csr_matrix, n: int, seed: int = 0) -> sp.csr_matrix:
    """Keep a random ``n`` of each row's entries (rows with fewer keep them all)."""
    m = sp.csr_matrix(m)
    row = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    order = np.lexsort((np.random.default_rng(seed).random(m.nnz), row))  # shuffled within each row
    pos = np.empty(m.nnz, dtype=np.int64)
    pos[order] = np.arange(m.nnz) - m.indptr[row[order]]
    keep = pos < n
    out = sp.csr_matrix((m.data[keep], (row[keep], m.indices[keep])), shape=m.shape)
    out.sort_indices()
    return out


def evaluate_fold_in(run_dir: str | Path, overrides: dict | None = None, verbose: bool = True) -> pd.DataFrame:
    """How well do new-user ("fold-in") vectors recommend, compared with the learned ones?

    Two groups of players, in the ``players`` column:

    * ``warm``: a stand-in that works on every run. Every player's learned vector is ignored
      and rebuilt from (a random ``n`` of) their training games with the run's fixed item
      vectors; their test games are ranked exactly as in ``train`` (training and validation
      games excluded). ``n_input="all"`` uses every training game, so ``learned`` there
      reproduces the run's own test numbers. For ``mean``/``bpr``, the archetype weights of
      the folded-in vector are compared with the player's learned weights (``arch_tv``:
      total-variation distance, 0 = identical; ``arch_same_top``: share of players whose main
      archetype is unchanged).
    * ``cold``: only for runs trained with ``split.cold_user_frac > 0`` (Part A's cold-start
      split). These players were left out of training entirely, as a real new visitor is.
      Each is rebuilt from (a random ``n`` of) their query games, and their target games are
      ranked with all query games excluded. There is no learned vector to compare with.

    Item-kNN gets the same games as input; popularity ignores them. Writes
    ``<run>/fold_in.csv`` and ``<results_dir>/fold_in/<run_name>.csv``.
    """
    run_dir = Path(run_dir)
    overrides = overrides or {}
    bad = [key for key in overrides if not key.startswith(("fold_in.", "results_dir"))]
    if bad:
        raise ValueError(f"only fold_in.* and results_dir can be set here, got {bad}")
    if not (run_dir / "embeddings.npz").exists():
        raise ValueError(f"{run_dir} has no embeddings.npz: pass the folder of an svd or lightgcn run")
    cfg = load_config(run_dir / "config.yaml", overrides)
    fcfg, ks = cfg.fold_in, cfg.eval.ks
    model = ServingModel.load(run_dir)
    # The run's own split: ablation runs re-split the prepared data with their seed, and a
    # cold-start run leaves its held-out players out.
    data = load_processed(cfg.data.processed_dir, cfg.split)
    if len(data.user_ids) != len(model.user_ids) or not np.array_equal(data.user_ids.astype(str), model.user_ids):
        raise ValueError(f"{cfg.data.processed_dir} is not the data {run_dir} was trained on")

    popularity = Popularity().fit(data.train)
    knn = ItemKNN(neighbors=cfg.model.knn_neighbors).fit(data.train)
    arche = model.archetypes
    learned_w = None if arche is None else arche.weights
    bpr_kwargs = {"steps": fcfg.steps, "lr": fcfg.lr, "reg": fcfg.reg, "prior": fcfg.prior, "seed": fcfg.seed}
    groups = [("warm", data.train, data.test, data.train + data.val)]
    if data.cold is not None:
        groups.append(("cold", data.cold.query, data.cold.target, data.cold.query))
        if verbose:
            print(f"[fold-in] cold-start players: {len(data.cold.user_ids)} held out of training; "
                  f"{data.cold.dropped} of their games are on no training player's list and were dropped",
                  flush=True)

    rows = []
    for players, given, truth, exclude in groups:
        for n_input in fcfg.eval_n_input:
            inputs = given if n_input == "all" else keep_at_most(given, int(n_input), fcfg.seed)
            knn_in = copy.copy(knn)
            knn_in.train = inputs  # item-kNN scores a player from whatever games they give it
            candidates = [("popularity", lambda: popularity), ("itemknn", lambda: knn_in),
                          ("mean", lambda: FoldInRecommender(model.item_factors, inputs, "mean")),
                          ("bpr", lambda: FoldInRecommender(model.item_factors, inputs, "bpr", **bpr_kwargs))]
            if players == "warm" and n_input == "all":
                candidates.insert(0, ("learned", lambda: _FixedVectors(model.user_factors, model.item_factors)))
            for method, build in candidates:
                t0 = time.time()
                rec = build()
                seconds = time.time() - t0
                row = {"players": players, "n_input": str(n_input), "method": method,
                       "mean_input": round(float(inputs.getnnz(axis=1).mean()), 2),
                       **evaluate(rec, truth, exclude, ks, cfg.eval.batch_users),
                       "fold_in_seconds": round(seconds, 2)}
                if players == "warm" and learned_w is not None and method in ("mean", "bpr"):
                    x = rec.user_factors.astype(np.float64)
                    if arche.center is not None:
                        x = x - arche.center
                    w = aa.solve_weights(x, arche.archetypes.astype(np.float64), iters=200)
                    row["arch_tv"] = float(0.5 * np.abs(w - learned_w).sum(1).mean())
                    row["arch_same_top"] = float((w.argmax(1) == learned_w.argmax(1)).mean())
                rows.append(row)
                if verbose:
                    sel = cfg.eval.select_metric
                    extra = f" | archetype TV {row['arch_tv']:.3f}, same top {row['arch_same_top']:.1%}" \
                        if "arch_tv" in row else ""
                    print(f"[fold-in] {players} n_input={n_input!s:>3} {method:10s} {sel} {row[sel]:.4f}{extra}",
                          flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "run_name", cfg.run_name)
    out = Path(cfg.results_dir) / "fold_in" / f"{cfg.run_name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    table.to_csv(run_dir / "fold_in.csv", index=False)
    return table


DIVERSITY_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def evaluate_rerank(run_dir: str | Path, diversities=DIVERSITY_GRID, n_candidates: int = 100,
                    similarity: str = "vectors", results_dir: str | None = None,
                    verbose: bool = True) -> pd.DataFrame:
    """Accuracy against diversity for MMR re-ranking of a trained run (see ``models/rerank``).

    For each ``diversity``, the run's learned vectors rank every player's games, and the top
    50 of the ``n_candidates`` best are re-ordered by MMR with ``similarity`` (``vectors``,
    the default, or ``tags``; see ``models/rerank``). Rows
    are scored on validation (``split="val"``, training games excluded) and on test
    (training and validation excluded), with the usual metrics plus, for each k:

    * ``ild@k``: intra-list distance, the mean pairwise Jaccard distance of the games' tag
      sets (genres and tags; 1 = no shared tags). With ``similarity="tags"`` this is what
      MMR optimizes, so it rises by construction; coverage and ``pop_share`` are measured
      independently of both similarities.
    * ``pop_share@k``: share of the top k that are among the 100 most played training games.

    ``delta``, ``delta_lo`` and ``delta_hi`` are the per-player paired change in the select
    metric against ``diversity = 0`` on the same split, with a 95% bootstrap interval (2,000
    resamples of players). ``diversity = 0`` is the run itself. Writes ``<run>/rerank_<similarity>.csv``
    and ``<results_dir>/rerank/<run_name>_<similarity>.csv``.
    """
    from .models.rerank import MMRReranker, intra_list_distance, tag_sets

    run_dir = Path(run_dir)
    if not (run_dir / "embeddings.npz").exists():
        raise ValueError(f"{run_dir} has no embeddings.npz: pass the folder of an svd or lightgcn run")
    cfg = load_config(run_dir / "config.yaml", {} if results_dir is None else {"results_dir": results_dir})
    ks = cfg.eval.ks
    model = ServingModel.load(run_dir)
    data = load_processed(cfg.data.processed_dir, cfg.split)
    if len(data.user_ids) != len(model.user_ids) or not np.array_equal(data.user_ids.astype(str), model.user_ids):
        raise ValueError(f"{cfg.data.processed_dir} is not the data {run_dir} was trained on")
    base = _FixedVectors(model.user_factors, model.item_factors)
    tags = tag_sets(model.items)
    popular = np.zeros(len(model.item_ids), dtype=bool)
    popular[np.argsort(-np.asarray(data.train.sum(0)).ravel())[:100]] = True

    sel = cfg.eval.select_metric
    kk = 20 if 20 in ks else max(ks)  # the k shown in the progress lines
    rng = np.random.default_rng(0)
    rows = []
    for split, truth, exclude in [("val", data.val, data.train), ("test", data.test, data.train + data.val)]:
        reference = None
        for d in sorted(set(float(x) for x in diversities) | {0.0}):
            t0 = time.time()
            rec = MMRReranker(base, exclude.tocsr(), similarity=similarity, tags=tags,
                              item_factors=model.item_factors, diversity=float(d),
                              n_candidates=n_candidates, depth=max(ks))
            metrics, table = evaluate_per_user(rec, truth, exclude, ks, cfg.eval.batch_users)
            lists = np.stack(table["top_items"].to_numpy())
            row = {"similarity": similarity, "split": split, "diversity": float(d), **metrics}
            for k in ks:
                row[f"ild@{k}"] = float(intra_list_distance(lists[:, :k], tags).mean())
                row[f"pop_share@{k}"] = float(popular[lists[:, :k]].mean())
            per_user = table[sel].to_numpy()
            if reference is None:
                reference = per_user
            diff = per_user - reference
            boots = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(2000)]
            row["delta"] = float(diff.mean())
            row["delta_lo"], row["delta_hi"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            if verbose:
                print(f"[rerank] {similarity} {split:4s} diversity={d:.1f} {sel} {row[sel]:.4f} "
                      f"({row['delta']:+.4f}, {row['delta_lo']:+.4f} to {row['delta_hi']:+.4f}) "
                      f"coverage@{kk} {row[f'coverage@{kk}']:.3f} ild@{kk} {row[f'ild@{kk}']:.3f} "
                      f"pop_share@{kk} {row[f'pop_share@{kk}']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.insert(0, "run_name", cfg.run_name)
    path = Path(cfg.results_dir) / "rerank" / f"{cfg.run_name}_{similarity}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    out.to_csv(run_dir / f"rerank_{similarity}.csv", index=False)
    return out
