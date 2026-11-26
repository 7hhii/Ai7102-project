"""Build publication figures and a Markdown table from calendar forecast scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd


METHODS = {"persistence": "Persistence", "ridge": "Ridge", "average": "Averaging",
           "gating": "Gating", "attention": "Attention"}
COLORS = {"persistence": "#525252", "ridge": "#997018", "average": "#12674d",
          "gating": "#2861a1", "attention": "#ac3653"}
BEGIN = "<!-- calendar-test-table:start -->"
END = "<!-- calendar-test-table:end -->"


def markdown_table(summary):
    rows = ["| Comparison | Method | Learning rate | Parameters | Test MSE | Test MAE |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lr = "—" if pd.isna(row.learning_rate) else f"{row.learning_rate:g}"
        def metric(mean, sd):
            return f"{mean:.4f}" if pd.isna(sd) else f"{mean:.4f} ± {sd:.4f}"
        rows.append(f"| {row.comparison.capitalize()} | {METHODS[row.method]} | {lr} | {row.parameters:,} | "
                    f"{metric(row.mse_mean, row.mse_sd)} | {metric(row.mae_mean, row.mae_sd)} |")
    return "\n".join(rows)


def refresh_readme(path, table):
    document = path.read_text(encoding="utf-8")
    if document.count(BEGIN) != 1 or document.count(END) != 1 or document.index(BEGIN) > document.index(END):
        raise ValueError("Expected one ordered pair of calendar table markers")
    before, _, rest = document.partition(BEGIN)
    _, _, after = rest.partition(END)
    path.write_text(f"{before}{BEGIN}\n\n{table}\n\n{END}{after}", encoding="utf-8")


def plot_leads(frame, path):
    primary = frame[frame.comparison == "primary"].pivot(index="lead", columns="method", values="mse")
    fig, (overall, detail) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, label in METHODS.items():
        overall.plot(primary.index, primary[name], label=label, color=COLORS[name],
                     linestyle="--" if name in ("persistence", "ridge") else "-")
    for name in ("gating", "attention"):
        detail.plot(primary.index, primary[name] - primary["average"], label=METHODS[name],
                    color=COLORS[name], marker=".", markersize=4)
    detail.axhline(0, color=COLORS["average"], linewidth=1, label="Averaging")
    for ax in (overall, detail):
        ax.set(xlabel="Forecast hour", xticks=[1, 6, 12, 18, 24], xlim=(1, 24))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    overall.set(title="All primary methods", ylabel="Mean squared error")
    detail.set(title="Neural methods relative to averaging", ylabel="Difference in mean squared error")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_architecture(config, path):
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 6))
    ax.axis("off")

    def box(x, y, width, label, color):
        ax.add_patch(FancyBboxPatch((x - width / 2, y - .28), width, .56,
                                   boxstyle="round,pad=0.05", facecolor=color, edgecolor="#596772"))
        ax.text(x, y, label, ha="center", va="center", fontsize=10)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#53616b"))

    widths = ", ".join(str(k) for k in config["kernels"])
    box(5, 5.6, 5.2, f"{config['lookback']} observed hours × 7 load and temperature features", "#e7eff4")
    box(5, 4.56, 5.7, f"Causal convolutions   |   widths {widths}   |   {config['channels']} channels each", "#e7eff4")
    arrow((5, 5.26), (5, 4.9))
    for x, title in [(1.65, "Average across kernels"), (5, "Gate kernels per channel"),
                     (8.35, "Self-attend across kernels")]:
        box(x, 3.25, 2.9, title, "#dceee9")
        arrow((5, 4.22), (x, 3.59))
        arrow((x, 2.91), (5, 2.28))
    box(5, 1.94, 6.6, "Layer normalization → temporal mean + latest feature → linear head", "#e7eff4")
    box(5, .69, 6.6, f"{config['horizon']}-hour forecast = latest temperature + {config['correction_weight']:g} × predicted change", "#f2ead8")
    arrow((5, 1.6), (5, 1.03))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(report, test, validation, leads, config, readme):
    for frame, name in ((test, "test_per_seed.csv"), (validation, "validation_per_seed.csv")):
        frame = frame.astype({"epoch": "Int64", "seed": "Int64"})
        frame.to_csv(report / name, index=False)
    by_method = ["comparison", "method", "learning_rate"]
    summary = test.groupby(by_method, sort=False, dropna=False).agg(
        parameters=("parameters", "first"), runs=("mse", "size"), mse_mean=("mse", "mean"),
        mse_sd=("mse", "std"), mae_mean=("mae", "mean"), mae_sd=("mae", "std")).reset_index()
    summary.to_csv(report / "test_summary.csv", index=False)
    by_lead = leads.groupby(by_method + ["lead"], sort=False, dropna=False)[["mse", "mae"]].mean().reset_index()
    by_lead.to_csv(report / "test_per_lead.csv", index=False)
    plot_leads(by_lead, report / "test_mse_by_lead.png")
    plot_architecture(config, report / "architecture.png")
    if readme:
        refresh_readme(readme, markdown_table(summary))
    print(markdown_table(summary))


def main():
    parser = argparse.ArgumentParser(description="Refresh the README table from a published calendar test summary")
    parser.add_argument("--summary", type=Path, default=Path("artifacts/calendar/test_summary.csv"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    refresh_readme(args.readme, markdown_table(pd.read_csv(args.summary)))


if __name__ == "__main__":
    main()
