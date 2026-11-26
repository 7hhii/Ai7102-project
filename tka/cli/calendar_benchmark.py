"""Reproduce the ETTh1 calendar comparison and generate its report tables and figures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tka.cli.download_data import EXPECTED_SHA256, REVISION
from tka.cli.evaluate import evaluate_checkpoint
from tka.data import file_hash, prepare, TARGET
from tka.experiment import evaluate_model, original_units, run_experiment, save_json, score
from tka.linear import DEFAULT_ALPHAS, fit_linear, linear_forecasts
from tka.reproducibility import environment


def aligned_scores(origins, prediction, target, expected_origins, expected_target):
    if not np.array_equal(origins, expected_origins):
        raise ValueError("Forecast origins differ from the calendar test origins")
    if not np.array_equal(target, expected_target):
        raise ValueError("Forecast targets differ from the calendar test targets")
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid test prediction shape or non-finite forecast")
    error = prediction - target
    leads = pd.DataFrame({"lead": np.arange(1, target.shape[1] + 1),
                          "mse": np.mean(error ** 2, axis=0),
                          "mae": np.mean(np.abs(error), axis=0)})
    return score(prediction, target), leads


def run_benchmark(data, output, device, readme=None):
    from tka.calendar_report import write_report

    primary_path = Path("configs/forecast.json")
    secondary_path = Path("configs/forecast-attention-lr0005.json")
    primary, secondary = [json.loads(path.read_text()) for path in (primary_path, secondary_path)]
    if (primary["split"] != "etth1_calendar" or primary["learning_rate"] != 0.001
            or primary["fusions"] != ["average", "gating", "attention"]
            or secondary != {**primary, "fusions": ["attention"], "learning_rate": 0.0005}):
        raise ValueError("The report requires the calendar comparison and its matched attention control")
    sets, scaling, dataset, frame = prepare(data, primary)
    if dataset["sha256"] != EXPECTED_SHA256:
        raise ValueError("The report requires the pinned ETTh1 dataset")
    output.mkdir(parents=True, exist_ok=False)
    report = output / "report"
    report.mkdir()
    splits = {}
    for name, (start, stop) in dataset["bounds"].items():
        splits[name] = {"first_hour": str(frame.date.iloc[start]), "last_hour": str(frame.date.iloc[stop - 1]),
                        "row_bounds": [start, stop], "hours": stop - start, "origins": len(sets[name])}
    sources = [Path("tka") / name for name in (
        "model.py", "data.py", "experiment.py", "linear.py", "reproducibility.py", "calendar_report.py",
        "cli/calendar_benchmark.py", "cli/evaluate.py", "cli/download_data.py")]
    sources.append(Path("requirements.txt"))
    runtime = environment()
    protocol = {
        "dataset_sha256": dataset["sha256"], "dataset_revision": REVISION, "splits": splits,
        "target": dataset["target"], "features": dataset["features"], "device": device,
        "environment": {key: runtime[key] for key in ("python", "platform", "packages")},
        "config_sha256": {str(p): file_hash(p) for p in (primary_path, secondary_path)},
        "source_sha256": {str(p): file_hash(p) for p in sources},
        "primary_config": primary, "secondary_config": secondary, "ridge_validation_grid": DEFAULT_ALPHAS,
        "selection": "Neural checkpoints minimize fixed-weight validation MSE, including epoch zero. Ridge minimizes validation MSE.",
        "aggregation": "MSE and MAE over all rolling origins and leads in original units, then equal mean of seed scores. Sample SD across seeds.",
        "test_exposure": "Retrospective. These test dates had been scored before. The secondary rate followed a sweep that missed its adoption threshold."
    }
    save_json(report / "protocol.json", protocol)
    expected = sets["test"]
    indices = expected.origins[:, None] + np.arange(primary["horizon"])
    truth = original_units(expected.values[:, TARGET].numpy()[indices], scaling)
    test_rows, validation_rows, lead_frames = [], [], []

    def record(identity, validation, origins, prediction, target):
        metrics, leads = aligned_scores(origins, prediction, target, expected.origins, truth)
        test_rows.append({**identity, **metrics})
        validation_rows.append({**identity, **validation})
        lead_frames.append(leads.assign(**identity))
        return metrics

    def baseline(name, parameters):
        return {"comparison": "primary", "method": name, "learning_rate": None,
                "seed": None, "epoch": None, "parameters": parameters}

    val, _, _ = evaluate_model(None, sets["val"], primary, scaling, device)
    _, pred, target = evaluate_model(None, expected, primary, scaling, device)
    record(baseline("persistence", 0), val, expected.origins, pred, target)

    ridge_dir = output / "ridge"
    fit = fit_linear(data, primary, DEFAULT_ALPHAS, ridge_dir)
    trials = pd.read_csv(ridge_dir / "alpha_search.csv")
    trials.drop(columns="fit_seconds").to_csv(report / "validation_ridge_grid.csv", index=False)
    if trials.loc[trials.mse.idxmin(), "alpha"] != fit["alpha"]:
        raise ValueError("Ridge coefficient selection differs from the validation grid")
    record(baseline("ridge", fit["parameters"]), {k: fit[k] for k in ("mse", "mae")},
           *linear_forecasts(ridge_dir, data, "test"))

    for comparison, config in (("primary", primary), ("secondary", secondary)):
        folder = output / comparison
        results = run_experiment(data, config, folder, device, label=f"Calendar {comparison}",
                                 evaluation_split="test")
        for row in results.itertuples(index=False):
            run = folder / f"{row.fusion}_seed{row.seed}"
            validation = evaluate_checkpoint(run / "checkpoint.pt", data, device, split="val")
            if not np.isclose(validation["mse"], row.val_mse_scaled * scaling["scale"][TARGET] ** 2):
                raise ValueError(f"Selected checkpoint validation score differs in {run}")
            identity = {"comparison": comparison, "method": row.fusion, "learning_rate": config["learning_rate"],
                        "seed": row.seed, "epoch": row.best_epoch, "parameters": row.parameters}
            with np.load(run / "predictions.npz", allow_pickle=False) as arrays:
                actual = record(identity, validation, arrays["origins"], arrays["prediction"], arrays["target"])
            if actual != {"mse": row.mse, "mae": row.mae}:
                raise ValueError(f"Saved test scores differ from the forecasts in {run}")
    write_report(report, pd.DataFrame(test_rows), pd.DataFrame(validation_rows),
                 pd.concat(lead_frames, ignore_index=True), primary, readme)
    print(f"Verified {len(test_rows)} sets of forecasts on {len(expected)} test origins. Report: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/calendar-benchmark"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--readme", type=Path, help="Refresh the marked results table in this Markdown file")
    args = parser.parse_args()
    run_benchmark(args.data, args.output, args.device, args.readme)


if __name__ == "__main__":
    main()
