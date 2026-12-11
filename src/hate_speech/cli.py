"""Command line entry point.

    hate-speech train            # download data, compare models, save the best
    hate-speech predict "text"   # classify one or more sentences
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from . import data
from .model import train_and_compare

MODEL_PATH = Path("models/best_model.joblib")


def cmd_train(args: argparse.Namespace) -> None:
    path = data.download(args.data)
    df = data.load(path)
    print(f"Loaded {len(df):,} tweets\n{df['label'].value_counts().to_string()}\n")
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=args.seed
    )
    results, fitted = train_and_compare(x_train, y_train, x_test, y_test, args.seed)
    for r in results:
        print(f"=== {r.name}: macro F1 {r.macro_f1:.3f} | hate F1 {r.hate_f1:.3f}\n{r.report}")
    best = results[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best.name], args.out)
    metrics = {r.name: {"macro_f1": round(r.macro_f1, 4), "hate_f1": round(r.hate_f1, 4)}
               for r in results}
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Best model: {best.name} -> {args.out}")


def cmd_predict(args: argparse.Namespace) -> None:
    model = joblib.load(args.model)
    for text, label in zip(args.text, model.predict(args.text), strict=True):
        print(f"{label:12s} | {text}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hate-speech", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train and compare models")
    t.add_argument("--data", type=Path, default=data.DEFAULT_PATH)
    t.add_argument("--out", type=Path, default=MODEL_PATH)
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=cmd_train)
    p = sub.add_parser("predict", help="Classify text with a trained model")
    p.add_argument("text", nargs="+")
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.set_defaults(func=cmd_predict)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
