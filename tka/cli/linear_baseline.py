"""Fit or evaluate the deterministic linear forecasting baseline."""
import argparse
import json
from pathlib import Path

from tka.experiment import save_json
from tka.linear import DEFAULT_ALPHAS, evaluate_linear, fit_linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("fit", help="Train on training windows, select alpha on validation")
    fit.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    fit.add_argument("--config", type=Path, default=Path("configs/forecast.json"))
    fit.add_argument("--output", type=Path, default=Path("runs/linear-baseline"))
    fit.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    evaluate = commands.add_parser("evaluate", help="Evaluate saved numeric coefficients without fitting")
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    evaluate.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "fit":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        print(fit_linear(args.data, config, args.alphas, args.output))
    else:
        metrics = evaluate_linear(args.model, args.data, args.split)
        print(metrics)
        if args.output:
            save_json(args.output, metrics)


if __name__ == "__main__":
    main()
