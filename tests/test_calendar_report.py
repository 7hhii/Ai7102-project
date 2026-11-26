"""Checks for report alignment, seed aggregation and split-specific publication."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tka.calendar_report import BEGIN, END, markdown_table, refresh_readme
from tka.cli.calendar_benchmark import aligned_scores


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
