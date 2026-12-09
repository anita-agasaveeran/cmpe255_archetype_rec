"""Hyperparameter tuning with Optuna, selected on the validation split only.

    python -m archetyperec.cli tune --config configs/dev.yaml --model lightgcn --trials 60

Each trial trains one model on the prepared split and scores it on **validation**
(``eval.select_metric``, nDCG@20 by default). The test split is never read here: a tuned
setting is checked on test afterwards, with several seeds, through the ``confirm.yaml``
ablation spec the study writes (see below).

* **LightGCN**: TPE sampler and a median pruner. The model reports its validation score at
  every evaluation epoch (``trial.report``), and a trial whose score is below the median
  of earlier trials at the same epoch is stopped. Search space: ``SPACES["lightgcn"]``.
* **svd, itemknn, ease, assoc**: their spaces are small grids (32, 5, 7 and 96 settings), so every
  setting is tried once (grid sampler) instead of sampling some twice.

The study is stored in SQLite, so an interrupted study resumes, and ``--trials`` is the
total: running again with a larger number adds the difference. Resuming with different
fixed settings (config file or ``--set``) is refused, since the trials would not compare.

Output, under ``<results_dir>/tuning/<study>/``:

* ``study.db``: the Optuna study (``optuna.load_study(study_name=<study>,
  storage="sqlite:///.../study.db")`` gives Optuna's own plots).
* ``trials.csv``: one row per trial: state, parameters, validation metrics, seconds, epochs.
* ``intermediate.csv``: validation score per trial and evaluation epoch (pruning curves).
* ``history.csv``: score and best-so-far per trial, in order (optimization history).
* ``importance.csv``: fANOVA parameter importance, when there are enough finished trials.
* ``best.yaml``: the best trial's settings as dotted overrides, for ``train --set``.
* ``confirm.yaml``: an ablation spec with ``default`` and ``tuned`` variants, so
  ``ablate --spec .../confirm.yaml`` compares them on test with paired seeds.

Every finished or pruned trial is also logged to TensorBoard's HParams dashboard, under
``<tensorboard_dir>/tuning/<study>``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config, load_config
from .data.dataset import load_processed
from .eval.metrics import evaluate
from .models import build_model
from .pipeline import _block_tensorflow_import, _flatten

# Each space maps a dotted config key to ("log", low, high), ("float", low, high),
# ("int", low, high, step) or ("cat", [values]).
SPACES: dict[str, dict[str, tuple]] = {
    "lightgcn": {
        "model.dim": ("cat", [32, 64, 128, 256]),
        "model.layers": ("int", 1, 4, 1),
        "model.lr": ("log", 1e-4, 1e-2),
        "model.reg": ("log", 1e-6, 1e-2),
        "model.batch_size": ("cat", [1024, 2048, 4096]),
        "model.edge_dropout": ("float", 0.0, 0.3),
    },
    "svd": {"model.svd_dim": ("int", 2, 64, 2)},
    "itemknn": {"model.knn_neighbors": ("cat", [20, 50, 100, 200, 400])},
    "ease": {"model.ease_lambda": ("cat", [10, 30, 100, 300, 1000, 3000, 10000])},
    "assoc": {
        "model.assoc_min_support": ("cat", [0.005, 0.01, 0.02, 0.05]),
        "model.assoc_min_confidence": ("cat", [0.05, 0.1, 0.2]),
        "model.assoc_max_len": ("cat", [2, 3]),
        "model.assoc_metric": ("cat", ["confidence", "lift"]),
        "model.assoc_agg": ("cat", ["sum", "max"]),
    },
}
# Settings that only say where files go, or that the tuner sets itself: not part of the
# fixed settings a resumed study is checked against.
_IGNORED = {"run_name", "artifacts_dir", "tensorboard_dir", "results_dir", "data.raw_dir", "model.device"}


def _grid(space: dict[str, tuple]) -> dict[str, list] | None:
    """Every value of an all-discrete space, or None if it has a continuous parameter."""
    grid = {}
    for key, spec in space.items():
        if spec[0] == "cat":
            grid[key] = list(spec[1])
        elif spec[0] == "int":
            grid[key] = list(range(spec[1], spec[2] + 1, spec[3]))
        else:
            return None
    return grid


def suggest(trial, space: dict[str, tuple]) -> dict:
    params = {}
    for key, spec in space.items():
        kind = spec[0]
        if kind == "log":
            params[key] = trial.suggest_float(key, spec[1], spec[2], log=True)
        elif kind == "float":
            params[key] = trial.suggest_float(key, spec[1], spec[2])
        elif kind == "int":
            params[key] = trial.suggest_int(key, spec[1], spec[2], step=spec[3])
        elif kind == "cat":
            params[key] = trial.suggest_categorical(key, list(spec[1]))
        else:
            raise ValueError(f"unknown parameter kind {kind!r} for {key}")
    return params


def _plain(value):
    """Python scalar for YAML/TensorBoard (Optuna returns numpy-free values, configs may not)."""
    return value.item() if isinstance(value, np.generic) else value


class Tuner:
    def __init__(self, config_path: str | Path, model: str, overrides: dict | None = None,
                 study_name: str | None = None, seed: int = 0, verbose: bool = True):
        if model not in SPACES:
            raise ValueError(f"no search space for {model!r}; choose from {sorted(SPACES)}")
        overrides = dict(overrides or {})
        tuned = [k for k in overrides if k in SPACES[model]]
        if tuned:
            raise ValueError(f"{tuned} are tuned; leave them out of --set")
        self.config_path, self.model, self.seed, self.verbose = str(config_path), model, seed, verbose
        self.overrides = {**overrides, "model.name": model}
        self.base = load_config(config_path, self.overrides)
        self.space = SPACES[model]
        self.study_name = study_name or f"{model}_{Path(config_path).stem}"
        self.out_dir = Path(self.base.results_dir) / "tuning" / self.study_name
        self.fixed = {k: v for k, v in _flatten(self.base.to_dict()).items()
                      if k not in _IGNORED and k not in self.space}
        self._data = None

    # ------------------------------------------------------------------ #
    @property
    def data(self):
        if self._data is None:
            self._data = load_processed(self.base.data.processed_dir)
        return self._data

    def config(self, params: dict) -> Config:
        return load_config(self.config_path, {**self.overrides, **params,
                                              "run_name": f"{self.study_name}_trial"})

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[tune] {msg}", flush=True)

    def study(self):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        grid = _grid(self.space)
        sampler = optuna.samplers.GridSampler(grid, seed=self.seed) if grid else \
            optuna.samplers.TPESampler(seed=self.seed, n_startup_trials=10, multivariate=True)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=self.base.model.eval_every * 3)
        study = optuna.create_study(study_name=self.study_name, storage=f"sqlite:///{self.out_dir / 'study.db'}",
                                    direction="maximize", sampler=sampler, pruner=pruner, load_if_exists=True)
        started = study.user_attrs.get("fixed")
        if started is None:
            study.set_user_attr("fixed", json.loads(json.dumps(self.fixed, default=str)))
            study.set_user_attr("config", self.config_path)
            study.set_user_attr("metric", f"val_{self.base.eval.select_metric}")
        else:
            now = json.loads(json.dumps(self.fixed, default=str))
            changed = sorted(k for k in set(started) | set(now) if started.get(k) != now.get(k))
            if changed:
                raise ValueError(f"study {self.study_name!r} was started with other settings for {changed}; "
                                 f"use the same --config/--set, or a new --study name")
        return study

    # ------------------------------------------------------------------ #
    def objective(self, trial) -> float:
        import optuna

        params = suggest(trial, self.space)
        cfg = self.config(params)
        data, sel = self.data, cfg.eval.select_metric
        model = build_model(cfg.model)

        t0 = time.time()

        def val_eval(m):  # validation only: tuning never reads the test split
            return evaluate(m, data.val, data.train, cfg.eval.ks, cfg.eval.batch_users)

        def on_epoch(epoch, record):
            if f"val_{sel}" not in record:
                return
            trial.report(record[f"val_{sel}"], epoch)
            if trial.should_prune():
                trial.set_user_attr("seconds", round(time.time() - t0, 2))
                trial.set_user_attr("epochs_run", epoch)
                raise optuna.TrialPruned(f"val_{sel} {record[f'val_{sel}']:.4f} at epoch {epoch}")

        model.fit(data.train, data.val, evaluate=val_eval, on_epoch=on_epoch, select_metric=sel)
        metrics = val_eval(model)
        history = getattr(model, "history", [])
        evaluated = [h for h in history if f"val_{sel}" in h]
        trial.set_user_attr("seconds", round(time.time() - t0, 2))
        trial.set_user_attr("epochs_run", len(history) or None)
        trial.set_user_attr("best_epoch", max(evaluated, key=lambda h: h[f"val_{sel}"])["epoch"] if evaluated else None)
        for k, v in metrics.items():
            trial.set_user_attr(f"val_{k}", float(v))
        return float(metrics[sel])

    def _hparams(self, study, trial) -> None:
        """Log one trial to TensorBoard's HParams dashboard."""
        import optuna

        if trial.state not in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED):
            return
        _block_tensorflow_import()
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            return
        sel = f"val_{self.base.eval.select_metric}"
        value = trial.value if trial.value is not None else \
            (trial.intermediate_values[max(trial.intermediate_values)] if trial.intermediate_values else None)
        if value is None:
            return
        metrics = {f"hparam/{sel}": float(value), "hparam/pruned": float(trial.state.name == "PRUNED")}
        metrics.update({f"hparam/{k}": float(v) for k, v in trial.user_attrs.items()
                        if k.startswith("val_") and k != sel and v is not None})
        params = {k.split(".")[-1]: _plain(v) for k, v in trial.params.items()}
        with SummaryWriter(log_dir=str(Path(self.base.tensorboard_dir) / "tuning" / self.study_name)) as w:
            w.add_hparams(params, metrics, run_name=f"trial_{trial.number:03d}")

    def _progress(self, study, trial) -> None:
        sel = f"val_{self.base.eval.select_metric}"
        params = ", ".join(f"{k.split('.')[-1]}={_plain(v):.3g}" if isinstance(v, float)
                           else f"{k.split('.')[-1]}={v}" for k, v in trial.params.items())
        value = "" if trial.value is None else f" {sel} {trial.value:.4f}"
        try:
            best = f" | best {study.best_value:.4f} (#{study.best_trial.number})"
        except ValueError:
            best = ""
        self._log(f"trial {trial.number:3d} {trial.state.name.lower()}{value} "
                  f"[{trial.user_attrs.get('seconds') or '-'}s, {trial.user_attrs.get('epochs_run') or '-'} ep] "
                  f"{params}{best}")

    # ------------------------------------------------------------------ #
    def run(self, trials: int, timeout: float | None = None):
        import optuna

        study = self.study()
        states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        grid = _grid(self.space)
        if grid:
            trials = min(trials, int(np.prod([len(v) for v in grid.values()])))
        done = len(study.get_trials(deepcopy=False, states=states))
        remaining = max(trials - done, 0)
        self._log(f"study {self.study_name}: {done} trials done, {remaining} to run "
                  f"({self.base.data.processed_dir}, val_{self.base.eval.select_metric})")
        if remaining:
            # A trial that crashed or was interrupted is re-counted, not retried as-is.
            study.optimize(self.objective, n_trials=remaining, timeout=timeout, gc_after_trial=True,
                           callbacks=[self._hparams, self._progress], catch=())
        self.export(study)
        return study

    def export(self, study) -> pd.DataFrame:
        import optuna

        out = self.out_dir
        trials = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs",
                                               "duration", "datetime_start"))
        trials.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in trials.columns]
        if "duration" in trials:
            trials["duration"] = trials["duration"].dt.total_seconds()
        trials.to_csv(out / "trials.csv", index=False)

        rows = [{"number": t.number, "epoch": e, "value": v}
                for t in study.trials for e, v in sorted(t.intermediate_values.items())]
        pd.DataFrame(rows, columns=["number", "epoch", "value"]).to_csv(out / "intermediate.csv", index=False)

        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        hist = pd.DataFrame([{"number": t.number, "value": t.value} for t in done], columns=["number", "value"])
        hist["best_so_far"] = hist["value"].cummax()
        hist.to_csv(out / "history.csv", index=False)

        if len(done) >= 4 and len(self.space) > 1:
            try:
                imp = optuna.importance.get_param_importances(study)
                pd.DataFrame({"param": list(imp), "importance": list(imp.values())}).to_csv(
                    out / "importance.csv", index=False)
            except (RuntimeError, ValueError) as e:  # e.g. a parameter that never varied
                self._log(f"parameter importance skipped: {e}")

        if done:
            best = {k: _plain(v) for k, v in study.best_params.items()}
            (out / "best.yaml").write_text(yaml.safe_dump(
                {"study": self.study_name, "trial": study.best_trial.number,
                 f"val_{self.base.eval.select_metric}": float(study.best_value), "set": best}, sort_keys=False))
            (out / "confirm.yaml").write_text(yaml.safe_dump(self.confirm_spec(best), sort_keys=False))
        return trials

    def confirm_spec(self, best: dict) -> dict:
        """Ablation spec comparing the tuned settings with the base config on test, over seeds."""
        base_set = {k: v for k, v in self.overrides.items() if k not in _IGNORED}
        return {"base_config": self.config_path, "name": f"tuned_{self.study_name}", "seeds": [0, 1, 2],
                "set": {**base_set, "archetypes.k": 0},
                "variants": {"default": {}, "tuned": best}}


def tune(config_path: str | Path, model: str, trials: int = 60, overrides: dict | None = None,
         study_name: str | None = None, timeout: float | None = None, seed: int = 0, verbose: bool = True):
    """Run (or resume) a study; returns the trials table."""
    tuner = Tuner(config_path, model, overrides, study_name, seed, verbose)
    tuner.run(trials, timeout)
    return pd.read_csv(tuner.out_dir / "trials.csv")


# --------------------------------------------------------------------------- #
# Fold-in settings
# --------------------------------------------------------------------------- #
# The BPR fold-in settings (config section `fold_in`), searched with a trained run's item
# vectors fixed. Steps are a short grid: run time grows with them.
FOLD_IN_SPACE: dict[str, tuple] = {
    "fold_in.steps": ("cat", [100, 200, 400]),
    "fold_in.lr": ("log", 1e-3, 1e-1),
    "fold_in.reg": ("log", 1e-4, 1e-1),
    "fold_in.prior": ("log", 0.1, 30.0),
}


def tune_fold_in(run_dir: str | Path, trials: int = 40, n_input: tuple = ("all", 3, 10),
                 max_users: int = 6000, study_name: str | None = None, timeout: float | None = None,
                 seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Tune the BPR fold-in settings for one trained run, on validation games only.

    A random ``max_users`` of the run's training players (with at least one validation
    game) are rebuilt from a random ``n`` of their training games, for each ``n`` in
    ``n_input``, and their validation games are ranked with every training game excluded.
    The score is the mean of ``val_<select_metric>`` over those sizes, so a visitor with 3
    games counts as much as one with a full library. Test games are never read; the
    held-out players of a cold-start run are not used either, so ``fold-in`` with the best
    settings gives an untouched test result. The run's current ``fold_in`` settings are the
    first trial, as the baseline.

    Output, under ``<results_dir>/tuning/<study>/`` (default study ``fold_in_<run_name>``):
    ``study.db``, ``trials.csv``, ``history.csv``, ``importance.csv`` and ``best.yaml``, as
    for the model studies.
    """
    import optuna

    from .models.fold_in import FoldInRecommender
    from .pipeline import keep_at_most

    run_dir = Path(run_dir)
    if not (run_dir / "embeddings.npz").exists():
        raise ValueError(f"{run_dir} has no embeddings.npz: pass the folder of an svd or lightgcn run")
    cfg = load_config(run_dir / "config.yaml")
    sel = cfg.eval.select_metric
    item_factors = np.load(run_dir / "embeddings.npz")["item_factors"]
    data = load_processed(cfg.data.processed_dir, cfg.split)  # the run's own split
    users = np.flatnonzero(data.val.getnnz(axis=1) > 0)
    rng = np.random.default_rng(seed)
    if len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    train, val = data.train[users], data.val[users]
    inputs = {str(n): train if n == "all" else keep_at_most(train, int(n), cfg.fold_in.seed) for n in n_input}

    name = study_name or f"fold_in_{cfg.run_name}"
    out = Path(cfg.results_dir) / "tuning" / name
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{out / 'study.db'}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=10, multivariate=True),
                                load_if_exists=True)
    if not study.trials:
        current = {key: getattr(cfg.fold_in, key.split(".")[1]) for key in FOLD_IN_SPACE}
        study.enqueue_trial(current)  # the run's settings, as the baseline
        study.set_user_attr("run_dir", str(run_dir))
        study.set_user_attr("metric", f"mean val_{sel} over n_input {list(map(str, n_input))}")

    def objective(trial) -> float:
        params = suggest(trial, FOLD_IN_SPACE)
        kwargs = {k.split(".")[1]: v for k, v in params.items()}
        t0 = time.time()
        scores = {}
        for n, given in inputs.items():
            rec = FoldInRecommender(item_factors, given, "bpr", seed=cfg.fold_in.seed, **kwargs)
            scores[n] = evaluate(rec, val, train, cfg.eval.ks, cfg.eval.batch_users)[sel]
            trial.set_user_attr(f"val_{sel}_n{n}", scores[n])
        trial.set_user_attr("seconds", round(time.time() - t0, 1))
        return float(np.mean(list(scores.values())))

    def progress(study, trial) -> None:
        if verbose and trial.value is not None:
            params = ", ".join(f"{k.split('.')[1]}={_plain(v):.3g}" for k, v in trial.params.items())
            per = ", ".join(f"{k[len(f'val_{sel}_'):]} {v:.4f}" for k, v in trial.user_attrs.items()
                            if k.startswith(f"val_{sel}_"))
            print(f"[tune fold-in] trial {trial.number:3d} {trial.value:.4f} ({per}) "
                  f"[{trial.user_attrs['seconds']}s] {params} | best {study.best_value:.4f} "
                  f"(#{study.best_trial.number})", flush=True)

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if verbose:
        print(f"[tune fold-in] study {name}: {len(users)} players, n_input {list(inputs)}, "
              f"{done} trials done, {max(trials - done, 0)} to run", flush=True)
    if trials > done:
        study.optimize(objective, n_trials=trials - done, timeout=timeout, callbacks=[progress], catch=())

    table = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    table.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in table.columns]
    if "duration" in table:
        table["duration"] = table["duration"].dt.total_seconds()
    table.to_csv(out / "trials.csv", index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    hist = pd.DataFrame([{"number": t.number, "value": t.value} for t in complete], columns=["number", "value"])
    hist["best_so_far"] = hist["value"].cummax()
    hist.to_csv(out / "history.csv", index=False)
    if len(complete) >= 4:
        try:
            imp = optuna.importance.get_param_importances(study)
            pd.DataFrame({"param": list(imp), "importance": list(imp.values())}).to_csv(
                out / "importance.csv", index=False)
        except (RuntimeError, ValueError) as e:
            if verbose:
                print(f"[tune fold-in] parameter importance skipped: {e}", flush=True)
    if complete:
        baseline = study.trials[0]
        (out / "best.yaml").write_text(yaml.safe_dump(
            {"study": name, "run_dir": str(run_dir), "trial": study.best_trial.number,
             "score": float(study.best_value), "baseline_score": baseline.value,
             "set": {k: _plain(v) for k, v in study.best_params.items()}}, sort_keys=False))
    return table
