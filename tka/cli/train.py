"""Run paired-seed kernel fusion comparisons on ETTh1."""
import argparse
import json
from pathlib import Path

from tka.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/forecast.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/main"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--label", default="ETTh1 experiment")
    parser.add_argument("--evaluation-split", choices=["val", "test"], default="val",
                        help="Use val while exploring; use test after freezing settings")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_experiment(args.data, config, args.output, args.device, label=args.label,
                   evaluation_split=args.evaluation_split)


if __name__ == "__main__":
    main()
