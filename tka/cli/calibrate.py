"""Calibrate one shared correction weight from archived validation forecasts."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from tka.experiment import calibrate_forecast, save_json, score


WEIGHTS = (0., .25, .5, .75, 1.)


@dataclass
class Forecasts:
    config: dict
    dataset: dict
    origins: np.ndarray
    target: np.ndarray
    persistence: np.ndarray
    models: dict


def load_forecasts(folder, split):
    run = json.loads((folder / "run.json").read_text())
    if run["evaluation_split"] != split:
        raise ValueError(f"Expected {split} predictions in {folder}")
    config = json.loads((folder / "config.json").read_text())
    if config.get("correction_weight", 1.) != 1.:
        raise ValueError(f"Weight fitting requires uncalibrated forecasts in {folder}")
    dataset = json.loads((folder / "dataset.json").read_text())
    with np.load(folder / "persistence_predictions.npz", allow_pickle=False) as data:
        origins, target, persistence = (data[k] for k in ("origins", "target", "prediction"))
    start, end = dataset["bounds"][split]
    horizon = config["horizon"]
    expected = np.arange(max(start, config["lookback"]), end - horizon + 1)
    shape = (len(expected), horizon)
    if not len(expected) or not np.array_equal(origins, expected):
        raise ValueError(f"Incomplete or misaligned {split} origins")
    if target.shape != shape or persistence.shape != shape:
        raise ValueError("Expected one target and persistence forecast per origin and lead")
    if not (np.isfinite(target).all() and np.isfinite(persistence).all()
            and (persistence == persistence[:, :1]).all()):
        raise ValueError("Invalid targets or persistence forecasts")

    models = {}
    for fusion in config["fusions"]:
        for seed in config["seeds"]:
            path = folder / f"{fusion}_seed{seed}" / "predictions.npz"
            with np.load(path, allow_pickle=False) as data:
                if not (np.array_equal(data["origins"], origins)
                        and np.array_equal(data["target"], target)):
                    raise ValueError(f"Forecast origins or targets differ in {path}")
                prediction = data["prediction"]
            if prediction.shape != shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid forecast in {path}")
            models[fusion, seed] = prediction
    return Forecasts(config, dataset, origins, target, persistence, models)


def fit_weight(validation):
    start, end = validation.dataset["bounds"]["val"]
    midpoint = (start + end) // 2
    fit = validation.origins + validation.config["horizon"] <= midpoint
    later = validation.origins >= midpoint
    if not fit.any() or not later.any():
        raise ValueError("Each validation half needs at least one complete forecast")
    target, baseline = validation.target[fit], validation.persistence[fit]
    predictions = np.stack([p[fit] for p in validation.models.values()])
    trials = []
    for weight in WEIGHTS:
        forecast = calibrate_forecast(predictions, baseline, weight)
        trials.append({"weight": weight, "mse": score(forecast, target)["mse"]})
    # The ascending grid favors the smaller correction when scores tie.
    selected = min(trials, key=lambda trial: trial["mse"])["weight"]
    selection = {"correction_weight": selected, "fit_target_rows": [start, midpoint],
                 "later_validation_target_rows": [midpoint, end],
                 "fit_origins": int(fit.sum()), "later_validation_origins": int(later.sum()),
                 "excluded_crossing_origins": int((~(fit | later)).sum()),
                 "dataset_sha256": validation.dataset["sha256"], "trials": trials,
                 "fusions": validation.config["fusions"], "tuning_seeds": validation.config["seeds"]}
    return selection, later


def compare(forecasts, mask, weight, period):
    target, baseline = forecasts.target[mask], forecasts.persistence[mask]
    rows = []
    for (fusion, seed), prediction in forecasts.models.items():
        raw = prediction[mask]
        calibrated = calibrate_forecast(raw, baseline, weight)
        row = {"period": period, "fusion": fusion, "seed": seed, "origins": len(target)}
        for name, p in (("original", raw), ("calibrated", calibrated), ("persistence", baseline)):
            row.update({f"{name}_{key}": value for key, value in score(p, target).items()})
        rows.append(row)
    return rows


def run_calibration(validation_dir, output, test_dir=None):
    validation_dir, output = Path(validation_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    validation = load_forecasts(validation_dir, "val")
    selection, later = fit_weight(validation)
    weight = selection["correction_weight"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        result = Path(temp) / "results"
        result.mkdir()
        save_json(result / "calibration.json", selection)
        rows = compare(validation, later, weight, "later_validation")
        source_dir, source = validation_dir, validation
        if test_dir is not None:
            source_dir = Path(test_dir)
            source = load_forecasts(source_dir, "test")
            if source.dataset != validation.dataset:
                raise ValueError("Validation and test dataset records differ")
            for key in ("lookback", "horizon", "kernels", "channels", "fusions",
                        "forecast_mode", "temporal_pooling"):
                if source.config.get(key) != validation.config.get(key):
                    raise ValueError(f"Validation and test configurations differ in {key}")
            rows.extend(compare(source, slice(None), weight, "archived_test"))
        for fusion, seed in source.models:
            name = f"{fusion}_seed{seed}"
            checkpoint = torch.load(source_dir / name / "checkpoint.pt",
                                    map_location="cpu", weights_only=True)
            if (checkpoint["config"] != source.config or checkpoint["fusion"] != fusion
                    or checkpoint["seed"] != seed or checkpoint.get("correction_weight", 1.) != 1.
                    or checkpoint["dataset"]["sha256"] != source.dataset["sha256"]):
                raise ValueError(f"Checkpoint does not match the original forecast run: {name}")
            checkpoint["correction_weight"] = weight
            dest = result / name
            dest.mkdir()
            torch.save(checkpoint, dest / "checkpoint.pt")
        scores = pd.DataFrame(rows)
        scores.to_csv(result / "per_seed.csv", index=False)
        summary = scores.drop(columns="seed").groupby(["period", "fusion"], sort=False).mean()
        summary.to_csv(result / "comparison.csv")
        result.rename(output)
    return selection, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=Path("artifacts/temporal-diagnostics/mean_last"))
    parser.add_argument("--test", type=Path, help="Optional reporting run to score after selecting the weight")
    parser.add_argument("--output", type=Path, default=Path("runs/forecast-calibration"))
    args = parser.parse_args()
    selection, summary = run_calibration(args.validation, args.output, args.test)
    print(f"Shared correction weight: {selection['correction_weight']:g}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
