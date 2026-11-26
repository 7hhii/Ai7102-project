"""Describe distributions and forecast bias in a historical Informer benchmark."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tka.data import file_hash, read_frame, split_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--study", type=Path, default=Path("artifacts/final-test"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.study / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(args.data) != protocol["dataset_sha256"]:
        raise ValueError("Dataset differs from frozen benchmark")
    output = args.output or args.study / "analysis"
    output.mkdir(parents=True, exist_ok=False)
    frame, _ = read_frame(args.data)
    dates = pd.to_datetime(frame.date)
    bounds = split_bounds(len(frame), protocol["config"]["split"], dates=dates)
    rows = []
    fig, ax = plt.subplots(figsize=(12, 4))
    study = slice(bounds["train"][0], bounds["test"][1])
    ax.plot(dates.iloc[study], frame.OT.iloc[study], color="black", linewidth=.5)
    for (name, (start, end)), color in zip(bounds.items(), ["steelblue", "orange", "seagreen"]):
        target = frame.OT.iloc[start:end]
        rows.append({"split": name, "rows": len(target), "first_date": str(dates.iloc[start]),
                     "last_date": str(dates.iloc[end - 1]), "ot_mean": float(target.mean()),
                     "ot_std": float(target.std(ddof=0)), "ot_min": float(target.min()),
                     "ot_max": float(target.max())})
        ax.axvspan(dates.iloc[start], dates.iloc[end - 1], color=color, alpha=.15, label=name)
    pd.DataFrame(rows).to_csv(output / "target_distribution_by_split.csv", index=False)
    ax.set(ylabel="Oil temperature (original units)", title="ETTh1 target history and frozen chronological splits")
    ax.legend(ncol=3)
    ax.grid(alpha=.15)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / "target_history.png", dpi=160)
    plt.close(fig)
    biases = []
    for path in sorted((args.study / "neural").glob("*_seed*/predictions.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            error = arrays["prediction"] - arrays["target"]
            biases.append({"run": path.parent.name, "mean_prediction_minus_target": float(error.mean()),
                           "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))})
    with np.load(args.study / "neural/persistence_predictions.npz", allow_pickle=False) as arrays:
        error = arrays["prediction"] - arrays["target"]
        biases.append({"run": "persistence", "mean_prediction_minus_target": float(error.mean()),
                       "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))})
    pd.DataFrame(biases).to_csv(output / "test_prediction_bias.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(biases).to_string(index=False))
    print(f"Descriptive analysis: {output.resolve()}")


if __name__ == "__main__":
    main()
