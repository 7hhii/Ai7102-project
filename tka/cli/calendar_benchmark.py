"""Reproduce the ETTh1 learned-versus-uniform kernel attention benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from tka.calendar_report import write_report
from tka.cli.download_data import EXPECTED_SHA256, REVISION
from tka.data import development_fold, file_hash, prepare, TARGET
from tka.experiment import (evaluate_model, fit_profile_weight, make_model, original_units, profile_inputs,
                            save_json, score, train_one, validate_config)
from tka.linear import DEFAULT_ALPHAS, fit_linear, linear_forecasts
from tka.reproducibility import environment, seed_everything


HORIZONS = (24, 96)
DEVELOPMENT = {
    "fit_start": "2016-07-01", "inner_stop_days": 28, "fold_seeds": [101, 202, 303],
    "folds": [{"name": "february", "start": "2017-02-01", "end_exclusive": "2017-03-01"},
              {"name": "june", "start": "2017-06-01", "end_exclusive": "2017-06-29"},
              {"name": "autumn", "start": "2017-09-27", "end_exclusive": "2017-10-25"}],
    "dataset_sha256": EXPECTED_SHA256,
}


def aligned_scores(origins, prediction, target, expected_origins, expected_target):
    if not np.array_equal(origins, expected_origins):
        raise ValueError("Forecast origins differ from the calendar test origins")
    if not np.array_equal(target, expected_target):
        raise ValueError("Forecast targets differ from the calendar test targets")
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid test prediction shape or non-finite forecast")
    error = prediction - target
    leads = pd.DataFrame({"lead": np.arange(1, target.shape[1] + 1),
                          "mse": np.mean(error ** 2, axis=0), "mae": np.mean(np.abs(error), axis=0)})
    return score(prediction, target), leads


def record(sets, scaling, identity, validation, origins, prediction, target):
    test = sets["test"]
    indices = test.origins[:, None] + np.arange(test.horizon)
    truth = original_units(test.values[:, TARGET].numpy()[indices], scaling)
    metrics, leads = aligned_scores(origins, prediction, target, test.origins, truth)
    row = dict(**identity, horizon=test.horizon, test_origins=len(test), validation_origins=len(sets["val"]),
               test_mse=metrics["mse"], test_mae=metrics["mae"],
               validation_mse=validation["mse"], validation_mae=validation["mae"])
    return row, leads.assign(method=identity["method"], horizon=test.horizon)


def development_pair(job, *, config, data):
    fold, seed = job
    sets, scaling, meta = development_fold(data, config, fold, DEVELOPMENT)
    outer = sets["score"]
    seed_everything(seed)
    baseline, _, truth = evaluate_model(None, outer, config, scaling, "cpu")
    rows = []
    with TemporaryDirectory() as temp:
        for rule in ("learned", "uniform"):
            settings = dict(config, attention_weights=rule)
            result, prediction, target = train_one(sets, settings, scaling, meta, "attention", seed,
                                                  Path(temp) / rule, "cpu", evaluation_split="score")
            np.testing.assert_array_equal(target, truth)
            metrics = score(prediction, truth)
            if metrics != {k: result[k] for k in metrics}:
                raise ValueError("Development scores differ from the selected model")
            rows.append(dict(period=fold["name"], horizon=config["horizon"], seed=seed, rule=rule,
                             epoch=result["best_epoch"], origins=len(outer), **metrics,
                             persistence_mse=baseline["mse"], persistence_mae=baseline["mae"]))
    return rows


def neural_run(job, *, data, base, output, device):
    method, seed = job
    uniform = method == "uniform_attention"
    fusion = "attention" if uniform else method
    config = dict(base, attention_weights="uniform") if uniform else base
    sets, scaling, meta, _ = prepare(data, config)
    folder = output / f"{method}_seed{seed}"
    seed_everything(seed)
    train_one(sets, config, scaling, meta, fusion, seed, folder, device)
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    result = json.loads((folder / "metrics.json").read_text())
    if (saved["config"] != config or saved["dataset"] != meta or saved["scaling"] != scaling
            or saved["fusion"] != fusion or saved["seed"] != seed or saved["evaluation_split"] != "test"
            or saved["best_epoch"] != result["best_epoch"]):
        raise ValueError(f"Incompatible checkpoint in {folder}")
    model = make_model(config, fusion).to(device)
    model.load_state_dict(saved["state_dict"])
    val, _, _ = evaluate_model(model, sets["val"], config, scaling, device)
    np.testing.assert_allclose(val["mse"], result["val_mse_scaled"] * scaling["scale"][TARGET] ** 2)
    _, pred, truth = evaluate_model(model, sets["test"], config, scaling, device)
    with np.load(folder / "predictions.npz") as archived:
        np.testing.assert_allclose(pred, archived["prediction"], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(truth, archived["target"])
        identity = dict(method=method, seed=seed, epoch=saved["best_epoch"],
                        parameters=sum(p.numel() for p in model.parameters()))
        row, leads = record(sets, scaling, identity, val, archived["origins"], archived["prediction"], truth)
    if (row["test_mse"], row["test_mae"], row["parameters"]) != (result["mse"], result["mae"], result["parameters"]):
        raise ValueError(f"Replayed scores or parameter count differ in {folder}")
    return row, leads


def baselines(data, config, sets, scaling, folder, device):
    def baseline(method, parameters, validation, origins, prediction, target):
        identity = dict(method=method, seed=None, epoch=None, parameters=parameters)
        return record(sets, scaling, identity, validation, origins, prediction, target)

    val, test = sets["val"], sets["test"]
    val_scores, _, _ = evaluate_model(None, val, config, scaling, device)
    _, pred, truth = evaluate_model(None, test, config, scaling, device)
    rows = [baseline("persistence", 0, val_scores, test.origins, pred, truth)]
    last, typical, actual = profile_inputs(val, scaling)
    weight = fit_profile_weight(last, typical, actual, config["correction_weight"])
    val_scores = score(last + weight * (typical - last), actual)
    last, typical, actual = profile_inputs(test, scaling)
    rows.append(baseline("fixed_blend", 1, val_scores, test.origins, last + weight * (typical - last), actual))
    ridge = folder / "ridge"
    fit = fit_linear(data, config, DEFAULT_ALPHAS, ridge)
    grid = pd.read_csv(ridge / "alpha_search.csv").drop(columns="fit_seconds").assign(horizon=config["horizon"])
    if grid.loc[grid.mse.idxmin(), "alpha"] != fit["alpha"]:
        raise ValueError("Ridge selection differs from its validation grid")
    rows.append(baseline("ridge", fit["parameters"], fit, *linear_forecasts(ridge, data, "test")))
    return rows, grid, {"fixed_profile_weight": weight, "ridge_alpha": fit["alpha"]}


def run_benchmark(data, output, device, readme=None, horizon=None, workers=4):
    path = Path("configs/forecast.json")
    base = json.loads(path.read_text())
    required = dict(split="etth1_calendar", lookback=144, horizon=24, kernels=[3, 7, 25], learning_rate=.001,
                    forecast_mode="daily_profile", temporal_pooling="mean_last", correction_weight=.5,
                    fusions=["average", "gating", "attention"], seeds=[11, 22, 33],
                    select_initial_checkpoint=True, zero_init_head=True)
    if (any(base.get(k) != v for k, v in required.items()) or base.get("profile_hours", 144) != 144
            or base.get("attention_weights", "learned") != "learned"):
        raise ValueError("Expected the three-kernel, six-day daily-profile calendar configuration")
    horizons = HORIZONS if horizon is None else (horizon,)
    for h in horizons:
        validate_config(dict(base, horizon=h))
    if file_hash(data) != EXPECTED_SHA256:
        raise ValueError("The benchmark requires the pinned ETTh1 dataset")
    if workers < 1:
        raise ValueError("workers must be positive")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    report = output / "report"
    output.mkdir(parents=True, exist_ok=False)
    report.mkdir()
    sources = ["tka/" + p for p in ("model.py", "data.py", "experiment.py", "linear.py", "reproducibility.py",
               "calendar_report.py", "cli/calendar_benchmark.py", "cli/download_data.py")]
    protocol = dict(dataset_sha256=EXPECTED_SHA256, dataset_revision=REVISION, primary_config=base,
                    primary_horizon=24, horizons=horizons, by_horizon={}, device=device,
                    development=dict(DEVELOPMENT, horizon=24, device="cpu") if 24 in horizons else None,
                    environment=environment(),
                    config_sha256={str(path): file_hash(path)}, source_sha256={p: file_hash(p) for p in sources},
                    ridge_validation_grid=DEFAULT_ALPHAS, metrics=["mse", "mae"],
                    comparison="Learned versus separately trained uniform attention. All value and output projections, residual connections, inputs, seeds and optimizer settings are matched.",
                    selection="Fit on training only; choose neural epochs (including zero), the fixed daily blend weight, and Ridge alpha by validation MSE. Development folds use a separate 28-day stopping block.",
                    aggregation="Average over all eligible origins and leads in original units, then equally over seeds. SD measures variation across training seeds.",
                    test_exposure="Retrospective calendar holdout; these dates were used in earlier experiments.")
    results, grids = [], []
    with ProcessPoolExecutor(workers if device == "cpu" else 1) as pool:
        if 24 in horizons:
            jobs = [(fold, seed) for fold in DEVELOPMENT["folds"] for seed in DEVELOPMENT["fold_seeds"]]
            run = partial(development_pair, config=base, data=data)
            development = [row for pair in pool.map(run, jobs) for row in pair]
            pd.DataFrame(development).to_csv(report / "development_per_seed.csv", index=False)
        for h in horizons:
            config = dict(base, horizon=h)
            sets, scaling, meta, frame = prepare(data, config)
            folder = output / f"h{h}"
            rows, grid, chosen = baselines(data, config, sets, scaling, folder, device)
            grids.append(grid)
            results.extend(rows)
            protocol["splits"] = {name: {"first_hour": str(frame.date.iloc[a]), "last_hour": str(frame.date.iloc[b - 1]),
                                         "hours": b - a, "row_bounds": [a, b]} for name, (a, b) in meta["bounds"].items()}
            protocol["by_horizon"][h] = dict(origins={k: len(v) for k, v in sets.items()}, **chosen)
            jobs = [(method, seed) for method in [*config["fusions"], "uniform_attention"] for seed in config["seeds"]]
            run = partial(neural_run, data=data, base=config, output=folder, device=device)
            results.extend(pool.map(run, jobs))
            print(f"Verified all seven methods at {h} hours", flush=True)
    save_json(report / "protocol.json", protocol)
    pd.concat(grids, ignore_index=True).to_csv(report / "validation_ridge_grid.csv", index=False)
    rows, leads = zip(*results)
    write_report(report, rows, leads, base["seeds"], readme)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/calendar-main"))
    parser.add_argument("--horizon", type=int, help="Run a single horizon (default: both 24 and 96 hours)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=4, help="Independent CPU training processes")
    parser.add_argument("--readme", type=Path, help="Refresh the marked table in this file")
    args = parser.parse_args()
    run_benchmark(args.data, args.output, args.device, args.readme, args.horizon, args.workers)


if __name__ == "__main__":
    main()
