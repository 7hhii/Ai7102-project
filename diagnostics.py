"""Validate a recent-feature neural head against matched controls and Ridge."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import evaluate_checkpoint
from tka.experiment import run_experiment, save_json, score, validate_config
from tka.linear import evaluate_linear, fit_linear


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_controls(folder, csv, config, device):
    """Reuse only identical data, seeds, optimization, and evaluation protocol."""
    folder = Path(folder)
    old_config = read_json(folder / "config.json")
    if old_config.get("temporal_pooling", "mean") != "mean":
        raise ValueError("Expected mean-pooled controls")
    if {k: v for k, v in old_config.items() if k != "temporal_pooling"} != {
            k: v for k, v in config.items() if k != "temporal_pooling"}:
        raise ValueError("Reused controls differ in shared settings")
    protocol = read_json(folder / "run.json")
    if protocol.get("evaluation_split") != "val" or protocol["device"] != device:
        raise ValueError("Reused controls require the same device and validation protocol")
    rows, checks = [], []
    for fusion in config["fusions"]:
        for seed in config["seeds"]:
            run = folder / f"{fusion}_seed{seed}"
            stored = read_json(run / "metrics.json")
            actual = evaluate_checkpoint(run / "checkpoint.pt", csv, device, split="val")
            if actual != {key: stored[key] for key in ["mse", "mae"]}:
                raise ValueError(f"Control re-evaluation differs: {run}")
            rows.append(stored)
            checks.append({"checkpoint": str(run / "checkpoint.pt").replace("\\", "/"),
                           "exact_match": True})
    return pd.DataFrame(rows), checks


def run_diagnostics(csv, definition, output, device="cpu"):
    base = read_json(definition["neural_base"])
    config = {**base, **definition["overrides"], **definition["screening_budget"]}
    validate_config(config)
    if config.get("temporal_pooling") != "mean_last":
        raise ValueError("This diagnostic expects the mean-plus-latest head")
    controls, control_checks = checked_controls(
        definition["control_directory"], csv, config, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "study.json", definition)
    save_json(output / "resolved_neural_config.json", config)
    root = Path(__file__).resolve().parent
    sources = [*root.glob("*.py"), *root.glob("tka/*.py"), *root.glob("tests/*.py"),
               *root.glob("configs/*.json"), root / "requirements.txt", root / "requirements-lock.txt"]
    save_json(output / "source_manifest.json", {
        str(path.relative_to(root)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)})
    save_json(output / "control_rechecks.json", control_checks)

    linear = fit_linear(csv, config, definition["linear_alphas"], output / "linear")
    rechecked_linear = evaluate_linear(output / "linear", csv, split="val")
    if rechecked_linear != {key: linear[key] for key in ["mse", "mae"]}:
        raise ValueError("Linear coefficient re-evaluation differs")
    print(f"Selected Ridge alpha={linear['alpha']:g}; validation MSE={linear['mse']:.6f}", flush=True)
    neural = run_experiment(csv, config, output / "mean_last", device,
                            label="Recent-feature head", evaluation_split="val")
    checks = []
    for row in neural.itertuples(index=False):
        run = output / "mean_last" / f"{row.fusion}_seed{row.seed}"
        expected = {key: read_json(run / "metrics.json")[key] for key in ["mse", "mae"]}
        actual = evaluate_checkpoint(run / "checkpoint.pt", csv, device, split="val")
        with np.load(run / "predictions.npz", allow_pickle=False) as arrays:
            array_metrics = score(arrays["prediction"], arrays["target"])
        if actual != expected or array_metrics != expected:
            raise ValueError(f"New-model re-evaluation differs: {run}")
        checks.append({"fusion": row.fusion, "seed": row.seed, "checkpoint_exact": True,
                       "prediction_array_exact": True})
    combined = pd.concat([controls.assign(pooling="mean"), neural.assign(pooling="mean_last")],
                         ignore_index=True)
    combined.to_csv(output / "neural_results.csv", index=False)
    summary = combined.groupby(["pooling", "fusion"], sort=False).agg(
        mse_mean=("mse", "mean"), mse_sd=("mse", "std"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        parameters=("parameters", "first"), seeds=("seed", "count"),
        epoch_zero_selections=("best_epoch", lambda x: int((x == 0).sum())))
    summary.to_csv(output / "neural_summary.csv")
    paired = combined.pivot(index=["fusion", "seed"], columns="pooling", values="mse")
    paired["recent_minus_mean_mse"] = paired.mean_last - paired["mean"]
    paired.to_csv(output / "paired_head_differences.csv")
    baseline = read_json(output / "mean_last/persistence.json")
    save_json(output / "verification.json", {"reused_controls": control_checks,
        "new_neural_checks": checks, "linear_coefficient_recheck_exact": True,
        "evaluation_split": "val", "test_evaluated": False})

    methods = list(config["fusions"])
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, name, label in [(-.2, "mean", "Historical mean"),
                                (.2, "mean_last", "Mean + latest features")]:
        values = summary.loc[name].loc[methods]
        ax.bar(x + offset, values.mse_mean, .4, yerr=values.mse_sd,
               capsize=3, label=label)
    ax.axhline(baseline["mse"], color="black", linestyle="--", label="Persistence")
    ax.axhline(linear["mse"], color="purple", linestyle=":", label="Selected linear Ridge")
    ax.set(xticks=x, xticklabels=methods, ylabel="Validation MSE (original units squared)",
           title="ETTh1 recent-feature head diagnostic: three seeds")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)

    rows = []
    for (pooling, fusion), row in summary.iterrows():
        rows.append(f"| {pooling} | {fusion} | {row.mse_mean:.4f} +/- {row.mse_sd:.4f} | "
                    f"{row.mae_mean:.4f} +/- {row.mae_sd:.4f} | {int(row.parameters)} | "
                    f"{int(row.epoch_zero_selections)}/{int(row.seeds)} |")
    trained = int((neural.best_epoch > 0).sum())
    better = int((neural.mse < baseline["mse"] - 1e-10).sum())
    report = f"""# Recent-feature head and linear baseline diagnostic

Validation only: nine new neural runs, nine verified reused controls, and a
deterministic Ridge baseline selected from five regularization values.
All use 96-hour history, the same seven features, 24-hour forecasts, the same
train-only scaling and ETT split, and 2,857 rolling validation windows.

## Results

Neural values are mean +/- sample standard deviation across seeds 101/202/303.

| Pooling | Fusion | Validation MSE | Validation MAE | Parameters | Epoch zero retained |
| --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Persistence: **MSE {baseline['mse']:.4f}; MAE {baseline['mae']:.4f}**.
Selected linear Ridge: **MSE {linear['mse']:.4f}; MAE {linear['mae']:.4f}**,
alpha {linear['alpha']:g}, {linear['parameters']} coefficients/intercepts.
The linear model is deterministic; training-seed variability is not applicable.
All alpha trials are in `linear/alpha_search.csv`.

![Comparison](comparison.png)

## Controls and limitations

The new head concatenates the historical mean of fused features with the most
recent fused feature vector. It adds 384 weights to each neural model; this
comparison changes available information and capacity together. It does not
isolate information retention at an equal parameter count. Convolution widths
3/7/25, channels 16, training settings, residual output, zero-head initialization,
epoch-zero selection, maximum 15 epochs and patience 4 are fixed.

The mean-pooled controls are reused from `artifacts/head-ablation/residual`
(source commit `{definition['control_source_commit']}`). Shared configurations
and device match exactly and all nine checkpoints were re-evaluated before
reuse. The last study's direct-temperature controls are not used here.
Body initialization is unchanged by the new head; temporal pooling defaults to
the old mean for legacy checkpoints.

The linear model fits regularized changes from the latest temperature using
all 96 x 7 historical inputs flattened in time-major order. It fits training
windows only and selects alpha from the prespecified grid using validation MSE.
It uses float64 Cholesky solves with one BLAS thread, saves numeric coefficients,
and uses the same target scaling and rolling-origin metric definition as the
neural models. Its parameter count differs from the neural models.

Of the nine new neural runs, {trained} retained trained checkpoints and {better}
beat persistence on validation MSE. Read `neural_results.csv` for each selected
epoch and `paired_head_differences.csv` for matched-seed changes. Negative paired
differences favor the new head. Three seeds and repeated use of one validation
period do not establish statistical significance or final generalization.
Report attention's result alongside averaging, gating, and both baselines even
when another method is better. Epoch-zero predictions are persistence, not
learned gains. The earlier starter smoke run exposed test scores; this study
performs no test evaluation.

## Reproduce

After the root README setup and dataset download:

```powershell
python diagnostics.py --output runs/temporal-diagnostics-reproduction
```

Evaluate an archived new-head model without training:

```powershell
python evaluate.py --checkpoint artifacts/temporal-diagnostics/mean_last/attention_seed101/checkpoint.pt --data data/ETTh1.csv --split val
python linear_baseline.py evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split val
```

Replace method and seed for the other new models. Reused controls remain in
their original artifact directory. `verification.json` records exact checkpoint,
prediction-array, and linear-coefficient rechecks. Configurations, histories,
predictions, scaler, dataset digest, source hashes, and environments are saved.
The study has not selected or evaluated a final test model.
"""
    (output / "README.md").write_text(report, encoding="utf-8")
    print(summary.to_string())
    print(f"Trained corrections retained: {trained}/9; MSE better than persistence: {better}/9")
    print("All checkpoint and linear coefficient rechecks passed. Test set not evaluated.")
    return summary, linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/temporal-diagnostics.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/temporal-diagnostics"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run_diagnostics(args.data, read_json(args.config), args.output, args.device)


if __name__ == "__main__":
    main()
