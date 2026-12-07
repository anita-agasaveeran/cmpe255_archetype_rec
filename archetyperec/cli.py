"""Command line entry point.

    python -m archetyperec download
    python -m archetyperec prepare  [--config configs/default.yaml] [--synthetic]
    python -m archetyperec train    [--config ...] [--set model.name=svd archetypes.k=8]
    python -m archetyperec compare  --models popularity itemknn svd lightgcn
    python -m archetyperec archetypes --run-dir artifacts/lightgcn_default --k 4 5 6 7 8 [--save]
    python -m archetyperec fold-in  --run-dir artifacts/lightgcn_default [--set fold_in.eval_n_input=[3,10]]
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
    p = sub.add_parser("fold-in", help="evaluate recommendations for new users built from the games they list")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="fold_in.* overrides, e.g. fold_in.steps=400")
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

    if args.command == "fold-in":
        from .pipeline import evaluate_fold_in

        try:
            table = evaluate_fold_in(args.run_dir, _overrides(args.set))
        except ValueError as e:
            raise SystemExit(str(e))
        cols = ["n_input", "method"] + [c for c in table.columns if c.startswith(("recall@", "ndcg@", "arch_"))]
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
