"""Run the frozen test comparison after validation-based architecture selection."""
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
from tka.linear import evaluate_linear
from tka.reproducibility import environment


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_final(csv, config_path, validation, output, device="cpu", code_revision=None):
    validation, output = Path(validation), Path(output)
    config = read_json(config_path)
    validate_config(config)
    screening = read_json(validation / "resolved_neural_config.json")
    shared_keys = set(screening) - {"epochs", "patience", "seeds", "temporal_pooling"}
    if any(config.get(key) != screening[key] for key in shared_keys):
        raise ValueError("Frozen shared model settings differ from validation study")
    table = pd.read_csv(validation / "neural_summary.csv")
    chosen = table.groupby("pooling", sort=False).mse_mean.mean().idxmin()
    if config.get("temporal_pooling", "mean") != chosen:
        raise ValueError("Frozen head does not match the common validation-MSE rule")
    if set(config["seeds"]) & set(screening["seeds"]):
        raise ValueError("Use the separate prespecified reporting seeds")
    model_folder = validation / "linear"
    linear_meta = read_json(model_folder / "model.json")
    if digest(csv) != linear_meta["dataset"]["sha256"]:
        raise ValueError("Dataset differs from the validation study")
    trials = pd.read_csv(model_folder / "alpha_search.csv")
    if float(trials.loc[trials.mse.idxmin(), "alpha"]) != linear_meta["alpha"]:
        raise ValueError("Linear alpha differs from validation selection")
    output.mkdir(parents=True, exist_ok=False)
    # Persist the protocol before the first test prediction is computed.
    protocol = {"status": "Frozen before this benchmark's test evaluation",
                "config": config, "config_sha256": digest(config_path),
                "architecture_selection": "Lowest mean validation MSE across methods and tuning seeds",
                "chosen_pooling": chosen, "validation_summary_sha256": digest(validation / "neural_summary.csv"),
                "linear_alpha": linear_meta["alpha"], "linear_coefficients_sha256": digest(model_folder / "model.npz"),
                "linear_alpha_search_sha256": digest(model_folder / "alpha_search.csv"),
                "dataset_sha256": linear_meta["dataset"]["sha256"],
                "code_revision": code_revision or environment()["git_commit"],
                "reporting_seeds": config["seeds"], "tuning_seeds": screening["seeds"],
                "prior_test_exposure": "Initial two-epoch smoke run printed test metrics",
                "test_used_for_further_tuning": False}
    save_json(output / "protocol.json", protocol)
    root = Path(__file__).resolve().parents[2]
    sources = [*root.glob("*.py"), *root.glob("tka/**/*.py"), *root.glob("tests/*.py"),
               *root.glob("configs/*.json"), root / "requirements.txt", root / "requirements-lock.txt"]
    save_json(output / "source_manifest.json", {
        str(path.relative_to(root)).replace("\\", "/"): digest(path) for path in sorted(sources)})
    print("Protocol saved; starting test comparison.", flush=True)
    results = run_experiment(csv, config, output / "neural", device,
                             label="Frozen ETTh1 test comparison", evaluation_split="test")
    linear = evaluate_linear(model_folder, csv, split="test")
    save_json(output / "linear_test_metrics.json", {**linear, "alpha": linear_meta["alpha"],
              "parameters": linear_meta["parameters"], "evaluation_split": "test",
              "model_reference": str(model_folder).replace("\\", "/")})
    persistence = read_json(output / "neural/persistence.json")
    summary = results.groupby("fusion", sort=False).agg(
        mse_mean=("mse", "mean"), mse_sd=("mse", "std"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        parameters=("parameters", "first"), seeds=("seed", "count"),
        epoch_zero_selections=("best_epoch", lambda x: int((x == 0).sum())))
    summary.to_csv(output / "neural_summary.csv")
    baseline_rows = [{"method": "persistence", "mse_mean": persistence["mse"],
        "mae_mean": persistence["mae"], "mse_sd": None, "mae_sd": None, "parameters": 0,
        "seeds": None, "epoch_zero_selections": None},
        {"method": "linear_ridge", "mse_mean": linear["mse"], "mae_mean": linear["mae"],
        "mse_sd": None, "mae_sd": None, "parameters": linear_meta["parameters"],
        "seeds": None, "epoch_zero_selections": None}]
    comparison = pd.concat([pd.DataFrame(baseline_rows), summary.reset_index().rename(columns={"fusion": "method"})],
                           ignore_index=True)
    comparison["mse_reduction_vs_persistence_percent"] = (
        100 * (persistence["mse"] - comparison.mse_mean) / persistence["mse"])
    comparison.to_csv(output / "test_comparison.csv", index=False)
    wide = results.pivot(index="seed", columns="fusion", values="mse")
    pd.DataFrame({"attention_minus_average_mse": wide.attention - wide.average,
                  "attention_minus_gating_mse": wide.attention - wide.gating}).to_csv(
        output / "paired_test_differences.csv")
    checks, leads = [], []
    for row in results.itertuples(index=False):
        run = output / "neural" / f"{row.fusion}_seed{row.seed}"
        stored = read_json(run / "metrics.json")
        expected = {key: stored[key] for key in ["mse", "mae"]}
        actual = evaluate_checkpoint(run / "checkpoint.pt", csv, device, split="test")
        with np.load(run / "predictions.npz", allow_pickle=False) as arrays:
            error = arrays["prediction"] - arrays["target"]
            if score(arrays["prediction"], arrays["target"]) != expected or actual != expected:
                raise ValueError(f"Final checkpoint recheck failed: {run}")
            for index in range(config["horizon"]):
                leads.append({"fusion": row.fusion, "seed": row.seed, "lead": index + 1,
                              "mse": float(np.mean(error[:, index] ** 2)),
                              "mae": float(np.mean(np.abs(error[:, index])))})
        checks.append({"fusion": row.fusion, "seed": row.seed, "checkpoint_exact": True,
                       "prediction_array_exact": True})
    pd.DataFrame(leads).to_csv(output / "neural_per_lead_metrics.csv", index=False)
    if digest(config_path) != protocol["config_sha256"] or digest(model_folder / "model.npz") != protocol["linear_coefficients_sha256"]:
        raise ValueError("Frozen config or linear coefficients changed during evaluation")
    if evaluate_linear(model_folder, csv, split="test") != linear:
        raise ValueError("Linear test metrics did not reproduce")
    save_json(output / "verification.json", {"neural_checks": checks,
        "linear_test_recheck_exact": True, "frozen_inputs_unchanged": True,
        "evaluation_split": "test", "post_test_tuning": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["mse", "mae"]):
        ax.bar(comparison.method, comparison[f"{metric}_mean"],
               yerr=comparison[f"{metric}_sd"].fillna(0), capsize=3)
        units = "original units squared" if metric == "mse" else "original units"
        ax.set(ylabel=f"Test {metric.upper()} ({units})")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Frozen ETTh1 test comparison: neural means and sample SD")
    fig.tight_layout()
    fig.savefig(output / "test_comparison.png", dpi=160)
    plt.close(fig)
    rows = []
    for row in comparison.itertuples(index=False):
        mse = f"{row.mse_mean:.4f}" + (f" +/- {row.mse_sd:.4f}" if pd.notna(row.mse_sd) else "")
        mae = f"{row.mae_mean:.4f}" + (f" +/- {row.mae_sd:.4f}" if pd.notna(row.mae_sd) else "")
        rows.append(f"| {row.method} | {mse} | {mae} | {int(row.parameters)} | "
                    f"{row.mse_reduction_vs_persistence_percent:.2f}% |")
    grid_note = ("Ridge's selected alpha is the grid's upper boundary."
                 if linear_meta["alpha"] == trials.alpha.max() else
                 "Ridge used a limited validation-selected alpha grid.")
    report = f"""# Frozen test comparison

`protocol.json` records the validation-selected architecture, budgets, seeds,
and data/model hashes before test evaluation. Ridge alpha {linear_meta['alpha']:g}
and coefficients were selected on validation and evaluated without refitting.

## Results

Errors use original units. Neural values are mean +/- sample SD over reporting
seeds; deterministic baselines have no training-seed SD. Negative reductions
indicate higher MSE than persistence.

| Method | MSE mean +/- sample SD | MAE mean +/- sample SD | Parameters | MSE reduction vs persistence |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

![Test comparison](test_comparison.png)

Metrics average forecast origins and leads after inverse scaling. Data and
split boundaries are in `neural/dataset.json`. Scaling uses training rows only;
observed history is available at each origin, with no future inputs.
Paired MSE differences are in `paired_test_differences.csv` (negative favors
attention); per-lead errors are in `neural_per_lead_metrics.csv`.

## Limitations

The study uses one dataset, one horizon, repeated validation, and limited seeds
and search budgets. Seed SD does not establish statistical significance.
An earlier two-epoch smoke run exposed test scores; subsequent choices used
validation only. No further tuning used this benchmark's test results.
{grid_note}

## Reproduction

Evaluate saved models from the repository root:

```bash
python -m tka.cli.evaluate --checkpoint "{output.as_posix()}/neural/{config['fusions'][0]}_seed{config['seeds'][0]}/checkpoint.pt" --data "{Path(csv).as_posix()}" --split test
python -m tka.cli.linear_baseline evaluate --model "{model_folder.as_posix()}" --data "{Path(csv).as_posix()}" --split test
```

`verification.json` records exact checkpoint, prediction-array, and Ridge checks.
Configurations, histories, scalers, environments, and source hashes are included.
Run `python -m tka.cli.final_benchmark --help` for retraining options.
"""
    (output / "README.md").write_text(report, encoding="utf-8")
    print(comparison.to_string(index=False))
    print("Frozen test benchmark finished; all exact rechecks passed.")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/final-frozen.json"))
    parser.add_argument("--validation", type=Path, default=Path("artifacts/temporal-diagnostics"))
    parser.add_argument("--output", type=Path, default=Path("runs/final-test"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--code-revision", help="Optional source commit when running outside a Git checkout")
    args = parser.parse_args()
    run_final(args.data, args.config, args.validation, args.output, args.device, args.code_revision)


if __name__ == "__main__":
    main()
