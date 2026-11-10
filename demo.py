"""Offline demo: generate data, train all three variants, evaluate, and plot."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from tka.data import FEATURES
from tka.experiment import run_experiment


def synthetic_frame(n=480, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    loads = np.stack([np.sin(2 * np.pi * t / (24 + 3 * i) + i)
                      + .2 * rng.normal(size=n) for i in range(6)], axis=1)
    oil = 30 + 2 * np.sin(2 * np.pi * t / 24) + loads[:, 0] + .1 * rng.normal(size=n)
    frame = pd.DataFrame(np.column_stack([loads, oil]), columns=FEATURES)
    frame.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq="h"))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory; default creates a unique runs/demo-* directory")
    parser.add_argument("--original", action="store_true",
                        help="Reproduce the original direct mean-head starter demo")
    args = parser.parse_args()
    # Run-relative paths let the demo work without editing it, even on repeat runs.
    Path("runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tka-input-") as temporary:
        csv = Path(temporary) / "synthetic.csv"
        synthetic_frame().to_csv(csv, index=False)
        output = args.output or Path("runs") / Path(temporary).name.replace("tka-input-", "demo-")
        config = {"lookback": 48, "horizon": 12, "kernels": [3, 7, 25], "channels": 8,
                  "batch_size": 32, "epochs": 3, "patience": 3, "learning_rate": .003,
                  "weight_decay": .0001, "split": "ratio", "seeds": [7],
                  "fusions": ["average", "gating", "attention"]}
        if not args.original:
            config.update(forecast_mode="residual", zero_init_head=True,
                          select_initial_checkpoint=True, temporal_pooling="mean_last")
        print("SYNTHETIC SMOKE TEST: these scores are not ETTh1 research results.", flush=True)
        run_experiment(csv, config, output, label="Synthetic offline demo")
        # Keep the exact input so checkpoints remain independently evaluable.
        (output / "synthetic.csv").write_bytes(csv.read_bytes())


if __name__ == "__main__":
    main()
