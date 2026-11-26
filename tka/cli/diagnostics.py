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

from tka.cli.evaluate import evaluate_checkpoint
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
    root = Path(__file__).resolve().parents[2]
    sources = [*root.glob("*.py"), *root.glob("tka/**/*.py"), *root.glob("tests/*.py"),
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
        stored = read_json(run / "metrics.json")
        expected = {key: stored[key] for key in ["mse", "mae"]}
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
           title="ETTh1 recent-feature head diagnostic")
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
    report = f"""# Recent-feature head and Ridge diagnostic

Validation comparison: {len(neural)} new neural runs and {len(controls)} reused
controls. Settings are in `resolved_neural_config.json`; data, scaling, and
environment records are under `mean_last/` and `linear/`.

## Results

Neural values are mean +/- sample SD across the configured seeds, in original units.

| Pooling | Fusion | Validation MSE | Validation MAE | Parameters | Epoch zero retained |
| --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Persistence: MSE {baseline['mse']:.4f}, MAE {baseline['mae']:.4f}.
Ridge: MSE {linear['mse']:.4f}, MAE {linear['mae']:.4f}, alpha {linear['alpha']:g},
{linear['parameters']} coefficients/intercepts. Alpha trials: `linear/alpha_search.csv`.

![Comparison](comparison.png)

{trained}/{len(neural)} neural runs retained learned corrections;
{better}/{len(neural)} beat persistence. Selected epochs are in `neural_results.csv`;
matched-seed changes are in `paired_head_differences.csv` (negative favors the new head).

## Controls and limitations

Mean-plus-latest pooling adds {config['channels'] * config['horizon']} weights,
changing information and capacity together. Mean-pooled controls come from
`{definition['control_directory']}`, source commit `{definition['control_source_commit']}`.
Shared settings, device, and checkpoint metrics were checked before reuse.
Ridge fits changes from flattened historical inputs using training windows
only and selects alpha by validation MSE; its parameter count differs.

Seed SD describes training variability, not uncertainty over new datasets.
One validation period was reused. An earlier smoke run exposed test scores;
this diagnostic evaluates validation only. Epoch-zero residual models are persistence.

## Reproduction

Evaluate saved models from the repository root:

```bash
python -m tka.cli.evaluate --checkpoint "{output.as_posix()}/mean_last/{config['fusions'][0]}_seed{config['seeds'][0]}/checkpoint.pt" --data "{Path(csv).as_posix()}" --split val
python -m tka.cli.linear_baseline evaluate --model "{output.as_posix()}/linear" --data "{Path(csv).as_posix()}" --split val
```

Run `python -m tka.cli.diagnostics --help` for retraining options.
`verification.json` records exact checkpoint, prediction-array, and Ridge checks.
"""
    (output / "README.md").write_text(report, encoding="utf-8")
    print(summary.to_string())
    print(f"Learned corrections: {trained}/{len(neural)}; better than persistence: {better}/{len(neural)}")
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
