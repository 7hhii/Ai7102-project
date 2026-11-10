"""Reproduce held-out metrics from a trusted local checkpoint without training."""
import argparse
from pathlib import Path

import torch

from tka.data import prepare
from tka.experiment import evaluate_model, make_model, save_json
from tka.reproducibility import seed_everything


def evaluate_checkpoint(checkpoint, csv, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    seed_everything(saved["seed"])
    config = saved["config"]
    sets, scaling, metadata, _ = prepare(csv, config, scaling=saved["scaling"])
    if metadata != saved["dataset"]:
        # JSON roundtrips are not involved: bounds are tuples in both paths.
        raise ValueError("Dataset contents, schema, or split differ from the checkpoint.")
    model = make_model(config, saved["fusion"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return evaluate_model(model, sets["test"], config, scaling, device)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", default=Path("data/ETTh1.csv"), type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = evaluate_checkpoint(args.checkpoint, args.data, args.device)
    print(metrics)
    if args.output:
        save_json(args.output, metrics)


if __name__ == "__main__":
    main()
