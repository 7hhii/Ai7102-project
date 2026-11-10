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

from evaluate import evaluate_checkpoint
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
                "prior_test_exposure": "Initial two-epoch starter smoke run printed test metrics",
                "test_used_for_further_tuning": False}
    save_json(output / "protocol.json", protocol)
    root = Path(__file__).resolve().parent
    sources = [*root.glob("*.py"), *root.glob("tka/*.py"), *root.glob("tests/*.py"),
               *root.glob("configs/*.json"), root / "requirements.txt", root / "requirements-lock.txt"]
    save_json(output / "source_manifest.json", {
        str(path.relative_to(root)).replace("\\", "/"): digest(path) for path in sorted(sources)})
    print("Frozen protocol saved. Starting test comparison; no subsequent tuning in this run.", flush=True)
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
        expected = {key: read_json(run / "metrics.json")[key] for key in ["mse", "mae"]}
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
    fig.suptitle("Frozen ETTh1 test comparison: neural means and sample SD over three seeds")
    fig.tight_layout()
    fig.savefig(output / "test_comparison.png", dpi=160)
    plt.close(fig)
    rows = []
    for row in comparison.itertuples(index=False):
        mse = f"{row.mse_mean:.4f}" + (f" +/- {row.mse_sd:.4f}" if pd.notna(row.mse_sd) else "")
        mae = f"{row.mae_mean:.4f}" + (f" +/- {row.mae_sd:.4f}" if pd.notna(row.mae_sd) else "")
        rows.append(f"| {row.method} | {mse} | {mae} | {int(row.parameters)} | "
                    f"{row.mse_reduction_vs_persistence_percent:.2f}% |")
    grid_note = ("The Ridge alpha grid ended at its selected upper boundary; it is a limited tuned "
                 "baseline, not a claim of exhaustive linear-model optimization."
                 if linear_meta["alpha"] == trials.alpha.max() else
                 "The Ridge alpha search used a limited prespecified grid, not exhaustive optimization.")
    report = f"""# Frozen ETTh1 test comparison

The shared configuration was fixed using validation evidence before this test
benchmark. All three fusion methods use the same residual mean-plus-latest head,
kernels 3/7/25, history 96, horizon 24, width 16, AdamW learning rate 0.001,
batch size 64, weight decay 0.0001, up to 30 epochs, patience 5, zero-head
initialization and validation selection including epoch zero. Reporting seeds
11/22/33 differ from tuning seeds 101/202/303. The linear model was not refit:
its alpha {linear_meta['alpha']:g} and coefficients were selected using validation.

## Test results

| Method | MSE mean +/- sample SD | MAE mean +/- sample SD | Parameters | MSE reduction vs persistence |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

![Test comparison](test_comparison.png)

Baseline scores are deterministic; no training-seed SD is assigned to them.
Neural SD reflects only three training runs, not uncertainty over independent
datasets. Negative reductions mean worse MSE than persistence. Use
`paired_test_differences.csv` for attention-minus-average and attention-minus-
gating comparisons on matching seeds; negative differences favor attention.
Parameter counts and modest seed counts should inform the interpretation.
No statistical significance is claimed from these summaries.

Test targets are rows [11520,14400), with 2,857 rolling windows and 24 leads
equally weighted after inverse scaling. Historical observed values are available
at each forecast origin; no future loads or temperatures enter the inputs.
Normalization is fit on training rows [0,8640) only. Validation [8640,11520)
selects epochs. The unused final 3,020 rows are not part of this protocol.

## Transparency and limits

The original two-epoch smoke test printed test scores before the subsequent
validation studies; the test period was not completely unseen. Later kernel,
head and alpha choices used validation only. `protocol.json` was saved before
this benchmark's first test prediction. No hyperparameters are changed in
response to these final test results. This is one dataset and one horizon,
with repeated use of one validation period and limited search budgets.
{grid_note}

## Reproduction

After setup and dataset download, evaluate without training:

```powershell
python evaluate.py --checkpoint artifacts/final-test/neural/attention_seed11/checkpoint.pt --data data/ETTh1.csv --split test
python linear_baseline.py evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split test
```

Replace method and seed to check the other eight neural models. All nine
checkpoints, their stored prediction arrays, and the linear test metrics were
independently re-evaluated and reproduced exactly; see `verification.json`.
Configs, seed-level results, validation/training histories, best epochs, data
hashes, scalers, environments, and source-file hashes are supplied. The neural
per-lead table contains all 24 lead errors for every seed and fusion method.
The selected linear coefficient files remain in the diagnostic artifact folder.

To retrain the complete frozen comparison in the recorded CPU environment:

```powershell
python final_benchmark.py --output runs/final-test-reproduction
```

Review the validation study and `configs/final-frozen.json` for configuration
selection. Training times and platform metadata can differ across machines.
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
