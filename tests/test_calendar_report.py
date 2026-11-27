"""Checks for forecast alignment, paired-seed aggregation and the published calendar design."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tka.calendar_report import BEGIN, END, METHODS, markdown_table, refresh_readme, write_report
from tka.cli.calendar_benchmark import HORIZONS, aligned_scores


class CalendarReportTests(unittest.TestCase):
    def test_scores_require_identical_ordered_origins_and_targets(self):
        origins = np.array([51, 52, 53])
        truth = np.arange(6).reshape(3, 2)
        prediction = truth + [1, 3]
        metrics, leads = aligned_scores(origins, prediction, truth, origins, truth)
        self.assertEqual(metrics, {"mse": 5., "mae": 2.})
        self.assertEqual(list(leads.mse), [1., 9.])
        with self.assertRaisesRegex(ValueError, "origins"):
            aligned_scores(origins[::-1], prediction, truth, origins, truth)
        with self.assertRaisesRegex(ValueError, "targets"):
            aligned_scores(origins, prediction, truth[::-1], origins, truth)
        with self.assertRaisesRegex(ValueError, "shape"):
            aligned_scores(origins, prediction[:, :1], truth, origins, truth)

    def test_default_report_matches_the_paired_design(self):
        root = Path(__file__).resolve().parents[1] / "artifacts/calendar"
        scored = pd.read_csv(root / "test_per_seed.csv")
        self.assertEqual(set(scored.horizon), set(HORIZONS))
        self.assertEqual(len(scored), 30)
        self.assertFalse(scored.duplicated(["horizon", "method", "seed"]).any())
        for horizon, group in scored.groupby("horizon"):
            self.assertEqual(set(group.method), set(METHODS))
            self.assertEqual(set(group.origins), {2996 - horizon + 1})
            for method in ("attention", "uniform_attention", "average", "gating"):
                self.assertEqual(set(group.loc[group.method == method, "seed"]), {11, 22, 33})
        summary = pd.read_csv(root / "test_summary.csv").set_index(["horizon", "method"]).sort_index()
        mean = scored.groupby(["horizon", "method"])[["mse", "mae"]].mean()
        np.testing.assert_allclose(summary[["mse_mean", "mae_mean"]], mean)
        folds = pd.read_csv(root / "development_per_seed.csv")
        self.assertEqual(set(folds.horizon), {24})
        self.assertEqual(set(folds.period), {"february", "june", "autumn"})
        paired = folds.pivot(index=["period", "seed"], columns="rule", values="mse")
        self.assertEqual(set(paired.columns), {"learned", "uniform"})
        self.assertEqual(len(paired), 9)
        self.assertFalse(paired.isna().any().any())

    def test_missing_or_duplicate_matched_seed_is_rejected(self):
        row = dict(horizon=24, method="attention", seed=11, epoch=1)
        with tempfile.TemporaryDirectory() as tmp:
            for rows in ([row], [row, row]):
                with self.assertRaisesRegex(ValueError, "seeds"):
                    write_report(Path(tmp), rows, [], [11, 22, 33])

    def test_readme_uses_the_published_summary(self):
        root = Path(__file__).resolve().parents[1]
        table = markdown_table(pd.read_csv(root / "artifacts/calendar/test_summary.csv"))
        original = (root / "README.md").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "README.md"
            path.write_text(original, encoding="utf-8")
            refresh_readme(path, table)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            path.write_text(END + BEGIN, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "markers"):
                refresh_readme(path, table)
