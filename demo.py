"""Run the 24-hour forecasting benchmark on a bundled ETTh1 sample with python demo.py."""
import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from tka.calendar_report import METHODS
from tka.cli.calendar_benchmark import baselines, neural_run
from tka.data import prepare

ROOT = Path(__file__).resolve().parent


def main():
    sample = ROOT / "examples" / "ETTh1-sample.csv"
    output = ROOT / "runs" / "demo"
    config = json.loads((ROOT / "configs" / "forecast.json").read_text(encoding="utf-8"))
    config.update(split="ratio", seeds=[11], epochs=3)
    seed = config["seeds"][0]
    sets, scaling, _, frame = prepare(sample, config)
    print(f"ETTh1 sample: {len(frame)} hourly readings, {config['lookback']} hours of history, "
          f"{config['horizon']}-hour forecasts on CPU.", flush=True)
    print("Chronological forecast windows: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        with warnings.catch_warnings():
            if sys.platform == "darwin":
                # Accelerate can report stale matmul flags. Predictions and scores are checked for finiteness.
                warnings.filterwarnings("ignore", category=RuntimeWarning,
                                        message=r"(divide by zero|overflow|invalid value) encountered in matmul$")
            controls, ridge_grid, _ = baselines(sample, config, sets, scaling, work, "cpu")
        if not np.isfinite(ridge_grid[["mse", "mae"]].to_numpy()).all():
            raise ValueError("Non-finite Ridge validation score")
        rows = [row for row, _ in controls]
        for method in [*config["fusions"], "uniform_attention"]:
            print(f"Training {METHODS[method]}...", flush=True)
            row, _ = neural_run((method, seed), data=sample, base=config, output=work, device="cpu")
            rows.append(row)

        table = pd.DataFrame(rows).set_index("method").loc[list(METHODS), ["test_mse", "test_mae"]]
        table = table.rename(index=METHODS, columns={"test_mse": "MSE", "test_mae": "MAE"})
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError("Non-finite holdout score")
        table.to_csv(work / "metrics.csv", index_label="method")
        origin = sets["test"].origins[0]
        leads = np.arange(1, config["horizon"] + 1)
        fig = Figure(figsize=(8, 4.5), layout="constrained")
        ax = fig.subplots()
        ax.plot(leads, frame["OT"].iloc[origin:origin + len(leads)], color="black", label="Observed")
        ax.axhline(frame["OT"].iloc[origin - 1], color="gray", linestyle=":", label="Persistence")
        for method, style in (("attention", "-o"), ("uniform_attention", "--")):
            with np.load(work / f"{method}_seed{seed}" / "predictions.npz") as saved:
                ax.plot(leads, saved["prediction"][0], style, markevery=4, label=METHODS[method])
        ax.set(title=f"First holdout forecast beginning {frame['date'].iloc[origin]}",
               xlabel="Forecast lead (hours)", ylabel="Oil temperature", xticks=[1, 6, 12, 18, 24])
        ax.legend()
        fig.savefig(work / "forecast.png", dpi=150)
        for name in ("metrics.csv", "forecast.png"):
            (work / name).replace(output / name)

    print("\nSample holdout scores (lower is better)")
    print(table.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nForecast plot: {output / 'forecast.png'}\nScore table:   {output / 'metrics.csv'}")


if __name__ == "__main__":
    main()
