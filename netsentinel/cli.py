"""Command-line interface: ``train`` / ``evaluate`` / ``predict``.

Examples
--------
    python -m netsentinel train --task both --models all
    python -m netsentinel train --task binary --models xgboost --save-bundle artifacts/xgb.joblib
    python -m netsentinel evaluate --bundle artifacts/xgb.joblib
    python -m netsentinel predict --bundle artifacts/xgb.joblib --samples 5
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .data import FEATURE_COLUMNS, RAW_COLUMNS, load_nsl_kdd
from .evaluate import compute_metrics, metrics_table
from .pipeline import (
    MODEL_NAMES,
    TASKS,
    load_prepared,
    load_bundle,
    save_bundle,
    save_plots,
    train_and_evaluate,
)


def _resolve_models(arg: str) -> list[str]:
    if arg == "all":
        return list(MODEL_NAMES)
    chosen = [m.strip() for m in arg.split(",") if m.strip()]
    bad = [m for m in chosen if m not in MODEL_NAMES]
    if bad:
        raise SystemExit(f"Unknown model(s): {bad}. Choose from {MODEL_NAMES} or 'all'.")
    return chosen


def _resolve_tasks(arg: str) -> list[str]:
    return list(TASKS) if arg == "both" else [arg]


def cmd_train(args: argparse.Namespace) -> int:
    prepared = load_prepared(data_dir=args.data_dir, download=not args.no_download)
    tasks = _resolve_tasks(args.task)
    models = _resolve_models(args.models)

    for task in tasks:
        print(f"\n=== Task: {task} ===")
        results = []
        for name in models:
            print(f"[train] {name} ...", flush=True)
            res = train_and_evaluate(task, name, prepared, epochs=args.epochs, verbose=args.verbose)
            results.append(res.metrics)
            print(
                f"  done in {res.train_seconds:.1f}s | "
                f"acc={res.metrics.accuracy:.4f} f1_macro={res.metrics.f1_macro:.4f}"
            )
            if not args.no_plots:
                for p in save_plots(res, out_dir=args.plots_dir):
                    print(f"  plot: {p}")
            if args.save_bundle and len(models) == 1 and len(tasks) == 1:
                save_bundle(res, args.save_bundle)
                print(f"  bundle: {args.save_bundle}")
        print(f"\nResults ({task}):")
        print(metrics_table(results))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle)
    ds = load_nsl_kdd(data_dir=args.data_dir, download=not args.no_download)
    x_test = bundle["transformer"].transform(ds.test[FEATURE_COLUMNS]).astype(np.float32)
    task = bundle["task"]
    y_test = (ds.test["is_attack"] if task == "binary"
              else ds.test["category"].map({c: i for i, c in enumerate(bundle["class_names"])})
              ).to_numpy(dtype=np.int64)

    model = bundle["model"]
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None
    m = compute_metrics(task, bundle["model_name"], y_test, y_pred, y_proba, bundle["class_names"])
    print(metrics_table([m]))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle)
    if args.input:
        df = pd.read_csv(args.input, header=None, names=RAW_COLUMNS).drop(columns=["difficulty"])
    else:
        ds = load_nsl_kdd(data_dir=args.data_dir, download=not args.no_download)
        df = ds.test.sample(n=args.samples, random_state=0).reset_index(drop=True)

    x = bundle["transformer"].transform(df[FEATURE_COLUMNS]).astype(np.float32)
    preds = bundle["model"].predict(x)
    names = bundle["class_names"]
    print(f"model={bundle['model_name']} task={bundle['task']}")
    for i, p in enumerate(preds):
        truth = f"  (actual: {df['label'].iloc[i]})" if "label" in df.columns else ""
        print(f"  row {i}: predicted = {names[int(p)]}{truth}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="netsentinel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", default="data_cache", help="NSL-KDD cache directory")
        p.add_argument("--no-download", action="store_true", help="never fetch data over the network")

    t = sub.add_parser("train", help="train and evaluate model(s)")
    add_common(t)
    t.add_argument("--task", choices=[*TASKS, "both"], default="both")
    t.add_argument("--models", default="all", help="'all' or comma-separated subset of " + str(MODEL_NAMES))
    t.add_argument("--epochs", type=int, default=15, help="MLP training epochs")
    t.add_argument("--plots-dir", default="docs/plots")
    t.add_argument("--no-plots", action="store_true")
    t.add_argument("--save-bundle", default=None, help="path to save a single-model bundle")
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a saved bundle on the test split")
    add_common(e)
    e.add_argument("--bundle", required=True)
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="predict with a saved bundle")
    add_common(pr)
    pr.add_argument("--bundle", required=True)
    pr.add_argument("--input", default=None, help="raw NSL-KDD-format CSV; omit to sample the test set")
    pr.add_argument("--samples", type=int, default=5)
    pr.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
