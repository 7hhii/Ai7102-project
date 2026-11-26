"""Reproduce held-out metrics from a trusted local checkpoint without training."""
import argparse
from pathlib import Path

import torch

from tka.data import prepare
from tka.experiment import evaluate_model, make_model, save_json
from tka.reproducibility import seed_everything


def evaluate_checkpoint(checkpoint, csv, device="cpu", split=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    seed_everything(saved["seed"])
    config = saved["config"]
    split = split or saved.get("evaluation_split", "test")
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    sets, scaling, metadata, _ = prepare(csv, config, scaling=saved["scaling"])
    if metadata != saved["dataset"]:
        # Tensor checkpoints retain tuple-valued split bounds.
        raise ValueError("Dataset contents, schema, or split differ from the checkpoint.")
    model = make_model(config, saved["fusion"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return evaluate_model(model, sets[split], config, scaling, device,
                          correction_weight=saved.get("correction_weight", 1.))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", default=Path("data/ETTh1.csv"), type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["val", "test"],
                        help="Default is the checkpoint's recorded evaluation split")
    args = parser.parse_args()
    metrics = evaluate_checkpoint(args.checkpoint, args.data, args.device, args.split)
    print(metrics)
    if args.output:
        save_json(args.output, metrics)


if __name__ == "__main__":
    main()
