"""Aggregate matched calendar forecasts and render the main benchmark table."""
import argparse
from pathlib import Path

import pandas as pd


METHODS = {"attention": "Learned attention", "uniform_attention": "Uniform attention",
           "average": "Plain kernel averaging", "gating": "Gating", "persistence": "Persistence",
           "fixed_blend": "Fixed daily blend", "ridge": "Ridge regression"}
BEGIN = "<!-- calendar-test-table:start -->"
END = "<!-- calendar-test-table:end -->"


def markdown_table(summary):
    horizons = sorted(summary.horizon.unique())
    scores = summary.set_index(["method", "horizon"], verify_integrity=True)
    if set(scores.index) != {(m, h) for m in METHODS for h in horizons}:
        raise ValueError("Incomplete calendar method/horizon comparison")
    columns = [f"{h}h {metric}" for h in horizons for metric in ("MSE", "MAE")]
    rows = ["| Method | " + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for name, label in METHODS.items():
        cells = [f"{scores.loc[(name, h), key]:.4f}" for h in horizons for key in ("mse_mean", "mae_mean")]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def refresh_readme(path, table):
    document = path.read_text(encoding="utf-8")
    if document.count(BEGIN) != 1 or document.count(END) != 1 or document.index(BEGIN) > document.index(END):
        raise ValueError("Expected one ordered pair of calendar table markers")
    before, _, rest = document.partition(BEGIN)
    _, _, after = rest.partition(END)
    path.write_text(f"{before}{BEGIN}\n\n{table}\n\n{END}{after}", encoding="utf-8")


def write_report(report, rows, leads, seeds, readme=None):
    paired = pd.DataFrame(rows).astype({"seed": "Int64", "epoch": "Int64"})
    for h, group in paired.groupby("horizon"):
        for method in METHODS:
            actual = group.loc[group.method == method, "seed"]
            expected = seeds if method in ("attention", "uniform_attention", "average", "gating") else [pd.NA]
            if actual.duplicated().any() or set(actual) != set(expected):
                raise ValueError(f"Incomplete or duplicate seeds for {method}, horizon {h}")
    ids = ["horizon", "method", "seed", "epoch", "parameters"]
    for split in ("test", "validation"):
        metrics = {f"{split}_{key}": key for key in ("origins", "mse", "mae")}
        frame = paired[ids + list(metrics)].rename(columns=metrics)
        frame.to_csv(report / f"{split}_per_seed.csv", index=False)
    groups = ["horizon", "method"]
    summary = paired.groupby(groups, sort=False).agg(
        runs=("test_mse", "size"), origins=("test_origins", "first"), parameters=("parameters", "first"),
        mse_mean=("test_mse", "mean"), mse_sd=("test_mse", "std"),
        mae_mean=("test_mae", "mean"), mae_sd=("test_mae", "std")).reset_index()
    table = markdown_table(summary)
    summary.to_csv(report / "test_summary.csv", index=False)
    by_lead = pd.concat(leads, ignore_index=True).groupby(groups + ["lead"], sort=False)[["mse", "mae"]].mean()
    by_lead.to_csv(report / "test_per_lead.csv")
    if readme:
        refresh_readme(readme, table)
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Refresh the README table from the calendar test summary")
    parser.add_argument("--summary", type=Path, default=Path("artifacts/calendar/test_summary.csv"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    refresh_readme(args.readme, markdown_table(pd.read_csv(args.summary)))


if __name__ == "__main__":
    main()
