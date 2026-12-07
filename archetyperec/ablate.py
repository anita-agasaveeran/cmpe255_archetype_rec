"""Ablation study: named config variants, each trained with several seeds.

A spec (see ``configs/ablations.yaml``) names a base config, the seeds, overrides for
every run, and the variants, each a set of dotted overrides:

    base_config: configs/dev.yaml
    name: dev
    seeds: [0, 1, 2]
    set: {model.epochs: 80, archetypes.k: 0}
    variants:
      default: {}
      layers_0: {model.layers: 0}
      outliers_off: {data.outliers.enabled: false}
      archetypes_uncentered: {archetypes.k: 5, archetypes.center: false}

A seed sets both ``model.seed`` and ``split.seed``, and every variant with the same seed
gets the same train/validation/test split, so variants are compared seed by seed
(paired). Each variant falls into one group, from the keys it overrides:

* ``model``: trained on the base data; directly comparable with ``default``.
* ``data``: any ``data.*`` key. Prepared once into its own ``processed_dir`` (with the
  base split seed, so cleaning is the same for every seed), then split per seed. These
  change the users, games or positives, so **their test set differs** from default's,
  and ``same_test_set`` is False in the summary.
* ``archetypes``: only ``archetypes.*`` keys. Archetypes are refitted on the saved
  ``default`` run of the same seed; ranking does not change, so only archetype numbers
  (``arch_*``, from ``profile.summarize``) are reported.

Output, under ``<results_dir>/ablations/<name>/``:

* ``seeds.csv``: one row per variant and seed. Finished rows are skipped when the
  study is run again, so an interrupted study resumes.
* ``summary.csv``: one row per variant: the mean and std over seeds of every metric,
  and for each the paired difference from ``default`` (``delta_<metric>_mean`` and
  ``_std``, over seeds).
* ``runs.csv``, ``per_user/``, ``history/``: the usual per-run results of ``train``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .archetypes.profile import fit_archetypes, summarize
from .config import Config, load_config
from .data.dataset import InteractionData
from .data.split import split_per_user
from .pipeline import prepare, run_row, train

DEFAULT = "default"


@dataclass
class Variant:
    name: str
    overrides: dict

    @property
    def group(self) -> str:
        keys = list(self.overrides)
        if any(k.startswith("data.") for k in keys):
            return "data"
        if keys and all(k.startswith("archetypes.") for k in keys):
            return "archetypes"
        return "model"

    @property
    def key(self) -> str:
        return json.dumps(self.overrides, sort_keys=True, default=str)


@dataclass
class Spec:
    base_config: str
    name: str
    seeds: list[int]
    base_set: dict
    variants: list[Variant]
    synthetic: bool = False

    @classmethod
    def load(cls, path: str | Path) -> "Spec":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {"base_config", "name", "seeds", "set", "variants", "synthetic"}
        if unknown:
            raise ValueError(f"unknown ablation spec keys: {sorted(unknown)}")
        variants = [Variant(str(n), dict(o or {})) for n, o in (raw.get("variants") or {}).items()]
        names = [v.name for v in variants]
        if DEFAULT not in names or next(v for v in variants if v.name == DEFAULT).overrides:
            raise ValueError(f"the spec needs a variant named {DEFAULT!r} with no overrides")
        for v in variants:
            bad = [k for k in v.overrides if k.split(".")[0] in ("run_name", "split") or k in ("model.seed",)]
            if bad:
                raise ValueError(f"variant {v.name!r} sets {bad}; seeds and splits are set by the runner")
        return cls(base_config=raw["base_config"], name=str(raw.get("name", Path(path).stem)),
                   seeds=[int(s) for s in raw.get("seeds", [0, 1, 2])], base_set=dict(raw.get("set") or {}),
                   variants=variants, synthetic=bool(raw.get("synthetic", False)))


class AblationRunner:
    def __init__(self, spec: Spec, base_overrides: dict | None = None, verbose: bool = True):
        self.spec, self.verbose = spec, verbose
        self.base = load_config(spec.base_config, {**spec.base_set, **(base_overrides or {})})
        self.base_overrides = base_overrides or {}
        self.out_dir = Path(self.base.results_dir) / "ablations" / spec.name
        self._data: dict[tuple[str, int], InteractionData] = {}

    # ------------------------------------------------------------------ #
    def run_name(self, variant: Variant, seed: int) -> str:
        return f"{self.spec.name}_{variant.name}_s{seed}"

    def config(self, variant: Variant, seed: int) -> Config:
        b = self.base
        overrides = {
            **self.spec.base_set, **self.base_overrides, **variant.overrides,
            "run_name": self.run_name(variant, seed), "model.seed": seed, "split.seed": seed,
            "artifacts_dir": str(Path(b.artifacts_dir) / "ablations" / self.spec.name),
            "tensorboard_dir": str(Path(b.tensorboard_dir) / "ablations" / self.spec.name),
            "results_dir": str(self.out_dir),
        }
        if variant.group == "data":
            overrides["data.processed_dir"] = f"{b.data.processed_dir}_{variant.name}"
        return load_config(self.spec.base_config, overrides)

    def data(self, cfg: Config, variant: Variant, seed: int) -> InteractionData:
        """Cleaned data for ``cfg`` (prepared once, with the base split seed), split with ``seed``."""
        processed = Path(cfg.data.processed_dir)
        if not (processed / "interactions.parquet").exists():
            if variant.group != "data":
                raise FileNotFoundError(f"{processed} has no prepared data: run `prepare` for the base config first")
            self._log(f"preparing {processed} for {variant.name}")
            prepare(load_config(self.spec.base_config, {**self.spec.base_set, **self.base_overrides,
                                                        **variant.overrides, "data.processed_dir": str(processed)}),
                    synthetic=self.spec.synthetic)
        key = (str(processed), seed)
        if key not in self._data:
            df = pd.read_parquet(processed / "interactions.parquet").drop(columns="split")
            items = pd.read_parquet(processed / "items.parquet")
            df = split_per_user(df, cfg.split.val_frac, cfg.split.test_frac, seed)
            self._data[key] = InteractionData.from_frame(df, items)
        return self._data[key]

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[ablate] {msg}", flush=True)

    # ------------------------------------------------------------------ #
    def plan(self, only: list[str] | None = None, seeds: list[int] | None = None) -> list[tuple[Variant, int]]:
        variants = self.spec.variants
        if only:
            missing = set(only) - {v.name for v in variants}
            if missing:
                raise ValueError(f"unknown variants: {sorted(missing)}")
            variants = [v for v in variants if v.name in only]
        order = {"model": 0, "data": 1, "archetypes": 2}  # archetype variants reuse the default runs
        variants = sorted(variants, key=lambda v: (v.name != DEFAULT, order[v.group]))
        return [(v, s) for v in variants for s in (seeds or self.spec.seeds)]

    def _train_row(self, variant: Variant, seed: int) -> dict:
        cfg = self.config(variant, seed)
        res = train(cfg, data=self.data(cfg, variant, seed))
        full = run_row(cfg, res)
        keep = ["run_name", "train_seconds", "epochs_run", "best_epoch", "n_users", "n_items"]
        return {**{k: full[k] for k in keep}, **{k: v for k, v in full.items() if k.startswith(("val_", "test_"))}}

    def _archetype_row(self, variant: Variant, seed: int) -> dict:
        default = next((v for v in self.spec.variants if v.name == DEFAULT))
        run_dir = self.config(default, seed).run_dir
        if not (run_dir / "embeddings.npz").exists():
            self._log(f"{variant.name} needs the default run for seed {seed}; training it")
            self._record(default, seed, self._train_row(default, seed))
        cfg = self.config(variant, seed)
        emb = np.load(run_dir / "embeddings.npz")
        items = pd.read_parquet(run_dir / "items.parquet")
        model = fit_archetypes(emb["user_factors"], emb["item_factors"], items, cfg.archetypes)
        summary = summarize(model, emb["item_factors"], cfg.archetypes.top_items)
        return {"run_name": run_dir.name, **{f"arch_{k}": v for k, v in summary.items()}}

    def _done(self) -> pd.DataFrame:
        path = self.out_dir / "seeds.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["variant", "seed", "overrides"])

    def _record(self, variant: Variant, seed: int, row: dict) -> None:
        done = self._done()
        done = done[~((done.variant == variant.name) & (done.seed == seed))]
        new = pd.DataFrame([{"variant": variant.name, "group": variant.group, "seed": seed,
                             "overrides": variant.key, **row}])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pd.concat([done, new], ignore_index=True).to_csv(self.out_dir / "seeds.csv", index=False)

    def run(self, only: list[str] | None = None, seeds: list[int] | None = None) -> pd.DataFrame:
        plan = self.plan(only, seeds)
        for n, (variant, seed) in enumerate(plan, 1):
            done = self._done()
            hit = done[(done.variant == variant.name) & (done.seed == seed) & (done.overrides == variant.key)]
            if len(hit):
                self._log(f"[{n}/{len(plan)}] {variant.name} seed {seed}: already done, skipped")
                continue
            self._log(f"[{n}/{len(plan)}] {variant.name} seed {seed} ({variant.group}) {variant.overrides}")
            row = self._archetype_row(variant, seed) if variant.group == "archetypes" else \
                self._train_row(variant, seed)
            self._record(variant, seed, row)
        table = summarize_ablations(self._done(), self.spec)
        table.to_csv(self.out_dir / "summary.csv", index=False)
        return table


def summarize_ablations(seeds_table: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Mean and std over seeds per variant, plus the paired difference from ``default``."""
    current = {v.name: v for v in spec.variants}
    df = seeds_table[seeds_table.apply(lambda r: r.variant in current and r.overrides == current[r.variant].key,
                                       axis=1)] if len(seeds_table) else seeds_table
    metrics = [c for c in df.columns if c.startswith(("test_", "val_", "arch_"))
               or c in ("train_seconds", "epochs_run", "best_epoch")]
    metrics = [c for c in metrics if pd.api.types.is_numeric_dtype(df[c])]
    base = df[df.variant == DEFAULT].set_index("seed")
    rows = []
    for v in spec.variants:
        part = df[df.variant == v.name]
        if not len(part):
            continue
        row = {"variant": v.name, "group": v.group, "overrides": v.key, "n_seeds": len(part),
               "same_test_set": v.group != "data"}
        for m in metrics:
            row[f"{m}_mean"] = part[m].mean()
            row[f"{m}_std"] = part[m].std(ddof=1) if len(part) > 1 else np.nan
        for m in metrics:
            if not m.startswith(("test_", "arch_")) or m not in base or base[m].isna().all():
                continue
            paired = part.set_index("seed")[m] - base[m].reindex(part.seed).to_numpy()
            paired = paired.dropna()
            row[f"delta_{m}_mean"] = paired.mean() if len(paired) else np.nan
            row[f"delta_{m}_std"] = paired.std(ddof=1) if len(paired) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ablate(spec_path: str | Path, only: list[str] | None = None, seeds: list[int] | None = None,
           overrides: dict | None = None, dry_run: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Run (or with ``dry_run`` only list) the study in ``spec_path``; returns the summary."""
    runner = AblationRunner(Spec.load(spec_path), overrides, verbose)
    if dry_run:
        return pd.DataFrame([{"variant": v.name, "group": v.group, "seed": s, "run_name": runner.run_name(v, s),
                              "overrides": v.key} for v, s in runner.plan(only, seeds)])
    return runner.run(only, seeds)
