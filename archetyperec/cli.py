"""Command line entry point.

    python -m archetyperec download
    python -m archetyperec prepare  [--config configs/default.yaml] [--synthetic]
    python -m archetyperec train    [--config ...] [--set model.name=svd archetypes.k=8]
    python -m archetyperec compare  --models popularity itemknn svd lightgcn
    python -m archetyperec archetypes --run-dir artifacts/lightgcn_default --k 4 5 6 7 8 [--save]
    python -m archetyperec ablate   --spec configs/ablations.yaml [--only default layers_0] [--seeds 0] [--dry-run]
    python -m archetyperec fold-in  --run-dir artifacts/lightgcn_default [--set fold_in.eval_n_input=[3,10]]
    python -m archetyperec rerank   --run-dir artifacts/lightgcn_default [--similarity vectors|tags] [--diversity 0 0.3 0.5]
    python -m archetyperec serve    --run-dir artifacts/lightgcn_default
"""
from __future__ import annotations

import argparse
import json

import yaml

from .config import load_config


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    # Split on whitespace too, so a quoted "a=1 b=2" works the same as a=1 b=2 in any shell.
    for pair in (p for chunk in pairs or [] for p in chunk.split()):
        key, _, value = pair.partition("=")
        if not key or not _:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        out[key] = yaml.safe_load(value)  # "8" -> 8, "true" -> True, "[10,20]" -> list
    return out


def format_ablations(table, metrics=("test_ndcg@20", "test_recall@20", "test_coverage@20", "best_epoch",
                                    "arch_variance_explained", "arch_min_share")):
    """``mean ± std`` per metric and the paired change from default, for printing."""
    import pandas as pd

    out = table[["variant", "group", "n_seeds"]].copy()
    for m in metrics:
        if f"{m}_mean" not in table or table[f"{m}_mean"].isna().all():
            continue
        out[m] = [("" if pd.isna(a) else f"{a:.4f}" if pd.isna(b) else f"{a:.4f} ± {b:.4f}")
                  for a, b in zip(table[f"{m}_mean"], table[f"{m}_std"])]
        if f"delta_{m}_mean" in table and m != "arch_variance_explained" and m != "arch_min_share":
            out[f"Δ {m}"] = ["" if pd.isna(d) else f"{d:+.4f}" for d in table[f"delta_{m}_mean"]]
    out.loc[~table.same_test_set.astype(bool), "variant"] += " *"
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="archetyperec")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p):
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config values")
        return p

    p = with_config(sub.add_parser("download", help="download the Steam dataset (~77 MB)"))
    p.add_argument("--overwrite", action="store_true")
    p = with_config(sub.add_parser("prepare", help="clean, filter and split the data"))
    p.add_argument("--synthetic", action="store_true", help="use generated data instead of Steam")
    with_config(sub.add_parser("train", help="train, evaluate, fit archetypes, save the run"))
    p = with_config(sub.add_parser("compare", help="train several models on the same split"))
    p.add_argument("--models", nargs="+", default=["popularity", "itemknn", "svd", "lightgcn"])
    p = sub.add_parser("archetypes", help="refit archetypes from a saved run for other K, without retraining")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--k", type=int, nargs="+", default=[4, 5, 6, 7, 8], help="archetype counts to try")
    p.add_argument("--save", action="store_true", help="make this fit (one K) the run's archetypes")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="archetypes.* overrides, e.g. archetypes.restarts=5")
    p = sub.add_parser("ablate", help="train named config variants with several seeds and summarise them")
    p.add_argument("--spec", default="configs/ablations.yaml")
    p.add_argument("--only", nargs="+", metavar="VARIANT", help="run only these variants")
    p.add_argument("--seeds", nargs="+", type=int, help="override the spec's seeds")
    p.add_argument("--dry-run", action="store_true", help="list the runs without training")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="overrides for every run, e.g. model.device=cuda")
    p = with_config(sub.add_parser("tune", help="tune hyperparameters with Optuna on the validation split"))
    p.add_argument("--model", default="lightgcn", choices=["lightgcn", "svd", "itemknn", "ease", "assoc", "fold_in"],
                   help="fold_in tunes the new-player settings of a trained run (needs --run-dir)")
    p.add_argument("--run-dir", help="for --model fold_in: the trained run whose game vectors are used")
    p.add_argument("--trials", type=int, default=60, help="total trials; a resumed study runs the difference")
    p.add_argument("--study", help="study name (default: <model>_<config name>)")
    p.add_argument("--timeout", type=float, help="stop starting new trials after this many seconds")
    p.add_argument("--seed", type=int, default=0, help="sampler seed")
    p = sub.add_parser("fold-in", help="evaluate recommendations for new users built from the games they list")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="fold_in.* overrides, e.g. fold_in.steps=400")
    p = sub.add_parser("rerank", help="accuracy vs. diversity of MMR re-ranking for a trained run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--diversity", type=float, nargs="+", help="MMR weights in [0, 1] (default: a grid)")
    p.add_argument("--candidates", type=int, default=100, help="games per player considered for re-ranking")
    p.add_argument("--similarity", default="vectors", choices=["vectors", "tags"],
                   help="vectors: the model's game vectors (games played by the same people); "
                        "tags: shared genres and Steam tags")
    p = sub.add_parser("serve", help="start the recommendation API")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        from .serving.api import create_app

        uvicorn.run(create_app(args.run_dir), host=args.host, port=args.port)
        return
    if args.command == "archetypes":
        from .pipeline import refit_archetypes

        try:
            table = refit_archetypes(args.run_dir, args.k, _overrides(args.set), save=args.save)
        except ValueError as e:
            raise SystemExit(str(e))
        print("\n" + table.to_string(index=False))
        return

    if args.command == "ablate":
        from .ablate import ablate

        try:
            table = ablate(args.spec, args.only, args.seeds, _overrides(args.set), dry_run=args.dry_run)
        except ValueError as e:
            raise SystemExit(str(e))
        if args.dry_run:
            print(table.to_string(index=False))
            return
        print("\n" + format_ablations(table).to_string(index=False))
        return
    if args.command == "tune" and args.model == "fold_in":
        from .tune import tune_fold_in

        if not args.run_dir:
            raise SystemExit("--model fold_in needs --run-dir")
        try:
            table = tune_fold_in(args.run_dir, args.trials, study_name=args.study, timeout=args.timeout,
                                 seed=args.seed)
        except ValueError as e:
            raise SystemExit(str(e))
        cols = [c for c in table.columns if c in ("number", "value", "seconds") or c.startswith(("fold_in.", "val_"))]
        print("\n" + table.sort_values("value", ascending=False)[cols].head(10).to_string(index=False))
        return
    if args.command == "tune":
        from .tune import tune

        try:
            table = tune(args.config, args.model, args.trials, _overrides(args.set), args.study, args.timeout,
                         args.seed)
        except ValueError as e:
            raise SystemExit(str(e))
        cols = [c for c in table.columns if c in ("number", "state", "value", "seconds", "best_epoch")
                or c.startswith("model.")]
        print("\n" + table.sort_values("value", ascending=False)[cols].head(10).to_string(index=False))
        return
    if args.command == "fold-in":
        from .pipeline import evaluate_fold_in

        try:
            table = evaluate_fold_in(args.run_dir, _overrides(args.set))
        except ValueError as e:
            raise SystemExit(str(e))
        cols = ["n_input", "method"] + [c for c in table.columns if c.startswith(("recall@", "ndcg@", "arch_"))]
        print("\n" + table[cols].to_string(index=False, float_format="%.4f"))
        return

    if args.command == "rerank":
        from .pipeline import DIVERSITY_GRID, evaluate_rerank

        try:
            table = evaluate_rerank(args.run_dir, args.diversity or DIVERSITY_GRID, args.candidates,
                                    args.similarity)
        except ValueError as e:
            raise SystemExit(str(e))
        cols = ["similarity", "split", "diversity", "ndcg@20", "delta", "delta_lo", "delta_hi", "recall@20", "coverage@20",
                "ild@20", "pop_share@20"]
        print("\n" + table[cols].to_string(index=False, float_format="%.4f"))
        return

    cfg = load_config(args.config, _overrides(args.set))
    if args.command == "download":
        from .data.download import download

        download(cfg.data.raw_dir, overwrite=args.overwrite)
    elif args.command == "prepare":
        from .pipeline import prepare

        print(json.dumps(prepare(cfg, synthetic=args.synthetic), indent=2))
    elif args.command == "train":
        from .pipeline import train

        res = train(cfg)
        print(json.dumps({k: res[k] for k in ("run_name", "model", "train_seconds", "test", "archetypes", "run_dir")
                          if k in res}, indent=2))
    elif args.command == "compare":
        from .pipeline import compare

        table = compare(cfg, args.models)
        cols = ["model", "train_seconds"] + [c for c in table.columns if c.startswith(("recall@", "ndcg@"))]
        print(table[cols].to_string(index=False))


if __name__ == "__main__":
    main()
