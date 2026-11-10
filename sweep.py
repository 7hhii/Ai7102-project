"""Compare prespecified settings using validation metrics only.

Select a shared setting by mean validation MSE over all fusion methods and
screening seeds. The generated selected_config.json restores the main epoch
budget and seeds for a later, explicitly requested final test comparison.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tka.experiment import run_experiment, save_json, validate_config


def summarize(results):
    summary = results.groupby(["setting", "fusion"], sort=False).agg(
        validation_mse=("mse", "mean"),
        validation_mse_std=("mse", lambda x: x.std(ddof=1) if len(x) > 1 else 0.),
        validation_mae=("mae", "mean"),
        validation_mae_std=("mae", lambda x: x.std(ddof=1) if len(x) > 1 else 0.),
        parameters=("parameters", "first"),
        mean_train_seconds=("train_seconds", "mean"),
        seeds=("seed", "count"))
    return summary.reset_index()


def run_sweep(csv, base_config, search, output, device="cpu"):
    output = Path(output)
    candidates = search["candidates"]
    names = [candidate["name"] for candidate in candidates]
    if not names or len(set(names)) != len(names):
        raise ValueError("Candidate names must be nonempty and unique")
    if any(Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError("Candidate names must be plain directory names")
    # Preserve target, split, optimizer, methods, and budgets across this kernel study.
    if any(set(candidate["overrides"]) - {"kernels", "lookback", "channels", "forecast_mode"}
           for candidate in candidates):
        raise ValueError("Search overrides may change kernels, lookback, channels, or forecast_mode")
    budget = search["screening_budget"]
    if set(budget) != {"epochs", "patience", "seeds"}:
        raise ValueError("Screening budget must contain epochs, patience, and seeds")
    configs = []
    for candidate in candidates:
        config = {**deepcopy(base_config), **candidate["overrides"], **budget}
        validate_config(config)
        configs.append(config)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "search.json", search)
    save_json(output / "base_config.json", base_config)
    source_root = Path(__file__).resolve().parent
    sources = [*source_root.glob("*.py"), *source_root.glob("tka/*.py"),
               *source_root.glob("configs/*.json"), source_root / "requirements-lock.txt"]
    save_json(output / "source_manifest.json", {
        str(path.relative_to(source_root)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)})
    rows = []
    for candidate, config in zip(candidates, configs):
        print(f"\nSetting {candidate['name']}: kernels={config['kernels']}, "
              f"forecast_mode={config.get('forecast_mode', 'direct')} (validation only)", flush=True)
        result = run_experiment(csv, config, output / candidate["name"], device,
                                label=f"Validation {candidate['name']}", evaluation_split="val")
        result.insert(0, "setting", candidate["name"])
        rows.append(result)
        combined = pd.concat(rows, ignore_index=True)
        combined.to_csv(output / "validation_results.csv", index=False)
        summarize(combined).to_csv(output / "validation_summary.csv", index=False)

    ranking = combined.groupby("setting", sort=False).mse.mean().sort_values(kind="stable")
    ranking.rename("mean_validation_mse_across_methods").to_csv(output / "setting_ranking.csv")
    selected_name = ranking.index[0]
    selected = next(item for item in candidates if item["name"] == selected_name)
    # Main seeds and training budget come from base_config, not screening_budget.
    final_config = {**deepcopy(base_config), **selected["overrides"]}
    save_json(output / "selected_config.json", final_config)
    save_json(output / "selection.json", {
        "selected_setting": selected_name,
        "criterion": "Lowest mean validation MSE across all fusion methods and screening seeds",
        "mean_validation_mse": float(ranking.iloc[0]),
        "evaluation_split": "val", "test_evaluated": False,
        "status": "Preliminary screening; no test result or statistical significance claimed"})

    table = summarize(combined)
    methods = list(base_config["fusions"])
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    width = .8 / len(methods)
    for index, method in enumerate(methods):
        values = table[table.fusion == method].set_index("setting").loc[names]
        offset = (index - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, values.validation_mse, width, label=method,
               yerr=values.validation_mse_std, capsize=3)
    baseline = json.loads((output / names[0] / "persistence.json").read_text(encoding="utf-8"))
    ax.axhline(baseline["mse"], color="black", linestyle="--", label="Persistence")
    ax.set(xticks=x, xticklabels=names, ylabel="Validation MSE (original units squared)",
           title=f"ETTh1 settings comparison: validation only, {base_config['horizon']}-hour forecast")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12))
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "validation_comparison.png", dpi=160)
    plt.close(fig)
    print(f"\nSelected shared setting: {selected_name}; validation MSE={ranking.iloc[0]:.6f}")
    print("Test set was not evaluated. Review validation results before freezing the final protocol.")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ETTh1.csv"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--search", type=Path, default=Path("configs/kernel-search.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/kernel-search"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    search = json.loads(args.search.read_text(encoding="utf-8"))
    run_sweep(args.data, base, search, args.output, args.device)


if __name__ == "__main__":
    main()
