"""Scientific checks for forecasting data, models, and evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from tka.cli.calibrate import run_calibration
from tka.cli.evaluate import evaluate_checkpoint
from tka.cli.sweep import run_sweep
from tka.data import FEATURES, prepare, split_bounds, TARGET
from tka.experiment import run_experiment
from tka.model import ForecastModel
from tka.linear import evaluate_linear, fit_linear
from tka.reproducibility import seed_everything


def synthetic_frame(n):
    rng = np.random.default_rng(7)
    t = np.arange(n)
    loads = np.stack([np.sin(2 * np.pi * t / (24 + 3 * i) + i)
                      + .2 * rng.normal(size=n) for i in range(6)], axis=1)
    oil = 30 + 2 * np.sin(2 * np.pi * t / 24) + loads[:, 0] + .1 * rng.normal(size=n)
    frame = pd.DataFrame(np.column_stack([loads, oil]), columns=FEATURES)
    frame.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq="h"))
    return frame


class ScientificChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.csv = self.root / "sample.csv"
        synthetic_frame(160).to_csv(self.csv, index=False)
        self.config = {"lookback": 12, "horizon": 4, "kernels": [3, 7], "channels": 4,
                       "batch_size": 32, "epochs": 1, "patience": 1,
                       "learning_rate": .001, "weight_decay": 0., "split": "ratio",
                       "seeds": [7], "fusions": ["attention"]}
        seed_everything(7)

    def tearDown(self):
        self.temporary.cleanup()

    def test_scaling_and_target_boundaries(self):
        frame = synthetic_frame(160)
        frame.loc[96:, "OT"] += 10000  # Test-only distribution shift must not affect scaler.
        frame.to_csv(self.csv, index=False)
        sets, scaling, metadata, _ = prepare(self.csv, self.config)
        self.assertAlmostEqual(scaling["mean"][TARGET], float(frame.iloc[:96].OT.mean()), places=4)
        for name, dataset in sets.items():
            start, end = metadata["bounds"][name]
            self.assertTrue(np.all(dataset.origins >= start))
            self.assertTrue(np.all(dataset.origins + self.config["horizon"] <= end))
            self.assertTrue(np.all(dataset.origins - self.config["lookback"] >= 0))
        self.assertEqual(sets["val"].origins[0], 96)
        self.assertEqual(split_bounds(17420, "ett")["test"], (11520, 14400))

    def test_etth1_calendar_dates_and_forecast_windows(self):
        frame = synthetic_frame(17420)
        dates = pd.date_range("2016-07-01", periods=len(frame), freq="h")
        frame["date"] = dates
        frame.loc[dates >= "2017-10-25", "OT"] += 10000
        frame.to_csv(self.csv, index=False)
        config = dict(self.config, split="etth1_calendar", lookback=96, horizon=24)
        sets, scaling, metadata, _ = prepare(self.csv, config)
        self.assertEqual(metadata["bounds"], {"train": (0, 11544), "val": (11544, 14424),
                                              "test": (14424, 17420)})
        self.assertAlmostEqual(scaling["mean"][TARGET], frame.loc[dates < "2017-10-25", "OT"].mean(),
                               places=4)
        expected = {"train": (96, 11520, 11425), "val": (11544, 14400, 2857),
                    "test": (14424, 17396, 2973)}
        for name, windows in sets.items():
            self.assertEqual((windows.origins[0], windows.origins[-1], len(windows)), expected[name])
            self.assertEqual(windows.origins[-1] + config["horizon"], metadata["bounds"][name][1])

    def test_calendar_split_uses_dates_when_input_extends_beyond_study(self):
        dates = pd.date_range("2016-06-30", "2018-06-27 23:00", freq="h")
        bounds = split_bounds(len(dates), "etth1_calendar", dates=dates)
        self.assertEqual(dates[bounds["train"][0]], pd.Timestamp("2016-07-01"))
        self.assertEqual(dates[bounds["val"][0]], pd.Timestamp("2017-10-25"))
        self.assertEqual(dates[bounds["test"][0]], pd.Timestamp("2018-02-22"))
        self.assertEqual(dates[bounds["test"][1]-1], pd.Timestamp("2018-06-26 23:00"))
        with self.assertRaisesRegex(ValueError, "June 26"):
            split_bounds(1000, "etth1_calendar", dates=dates[:1000])

    def test_shapes_gradients_and_kernel_axis(self):
        for fusion in ["average", "gating", "attention"]:
            model = ForecastModel(channels=4, kernels=[3, 7], horizon=4, fusion=fusion)
            prediction = model(torch.randn(2, 12, 7))
            self.assertEqual(tuple(prediction.shape), (2, 4))
            prediction.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            # Fusion must act independently at each time index.
            z = torch.randn(2, 12, 2, 4)
            changed = z.clone()
            changed[:, 5] += torch.randn(2, 2, 4) * 10
            original, perturbed = model.fuse(z), model.fuse(changed)
            torch.testing.assert_close(original[:, :5], perturbed[:, :5])
            torch.testing.assert_close(original[:, 6:], perturbed[:, 6:])

    def test_repeatability_checkpoint_and_hash_guard(self):
        first = run_experiment(self.csv, self.config, self.root / "first", label="test")
        second = run_experiment(self.csv, self.config, self.root / "second", label="test")
        np.testing.assert_array_equal(first[["mse", "mae"]], second[["mse", "mae"]])
        checkpoint = self.root / "first/attention_seed7/checkpoint.pt"
        metrics = evaluate_checkpoint(checkpoint, self.csv)
        self.assertEqual(metrics["mse"], float(first.iloc[0].mse))
        self.assertEqual(metrics["mae"], float(first.iloc[0].mae))
        with self.csv.open("a", encoding="utf-8") as stream:
            stream.write("\n")  # Even byte-only changes should invalidate provenance.
        with self.assertRaisesRegex(ValueError, "Dataset"):
            evaluate_checkpoint(checkpoint, self.csv)

    def test_calibrated_checkpoint_replays_archived_predictions(self):
        validation, test = self.root / "val", self.root / "test"
        run_experiment(self.csv, self.config, validation, evaluation_split="val")
        run_experiment(self.csv, self.config, test, evaluation_split="test")
        with self.assertRaisesRegex(ValueError, "Expected val"):
            run_calibration(test, self.root / "bad")
        output = self.root / "calibrated"
        _, comparison = run_calibration(validation, output, test)
        row = comparison.loc[("archived_test", "attention")]
        checkpoint = output / "attention_seed7/checkpoint.pt"
        self.assertEqual(evaluate_checkpoint(checkpoint, self.csv),
                         {"mse": row.calibrated_mse, "mae": row.calibrated_mae})

    def test_validation_experiment_never_evaluates_test(self):
        self.config.update(forecast_mode="residual", zero_init_head=True,
                           select_initial_checkpoint=True, temporal_pooling="mean_last")
        prepared = prepare(self.csv, self.config)
        prepared[0]["test"] = None  # Any test iteration or length access must fail.
        with patch("tka.experiment.prepare", return_value=prepared):
            result = run_experiment(self.csv, self.config, self.root / "validation",
                                    label="validation guard", evaluation_split="val")
        self.assertEqual(result.iloc[0].evaluation_split, "val")
        checkpoint = self.root / "validation/attention_seed7/checkpoint.pt"
        metrics = evaluate_checkpoint(checkpoint, self.csv)
        self.assertEqual(metrics["mse"], float(result.iloc[0].mse))

    def test_fixed_weight_selects_and_replays_the_calibrated_epoch(self):
        # The temperature trend slows on validation, so the full correction overshoots.
        frame = synthetic_frame(160)
        frame["OT"] = np.r_[np.arange(96), 95 + .4 * np.arange(1, 65)]
        frame.to_csv(self.csv, index=False)
        config = dict(self.config, learning_rate=.01, forecast_mode="residual",
                      zero_init_head=True, temporal_pooling="mean_last", select_initial_checkpoint=True)
        raw = run_experiment(self.csv, config, self.root / "raw", evaluation_split="val")
        folder = self.root / "fixed"
        fixed = run_experiment(self.csv, dict(config, correction_weight=.5), folder, evaluation_split="val")
        self.assertEqual(raw.iloc[0].best_epoch, 0)
        self.assertEqual(fixed.iloc[0].best_epoch, 1)
        self.assertLess(fixed.iloc[0].mse, raw.iloc[0].mse)

        checkpoint = folder / "attention_seed7/checkpoint.pt"
        self.assertEqual(evaluate_checkpoint(checkpoint, self.csv),
                         {"mse": fixed.iloc[0].mse, "mae": fixed.iloc[0].mae})
        saved = torch.load(checkpoint, weights_only=True)
        self.assertEqual(saved["correction_weight"], .5)
        self.assertAlmostEqual(fixed.iloc[0].val_mse_scaled * saved["scaling"]["scale"][TARGET] ** 2,
                               fixed.iloc[0].mse)
        with self.assertRaisesRegex(ValueError, "uncalibrated"):
            run_calibration(folder, self.root / "double")

    def test_residual_zero_head_is_exactly_persistence(self):
        x = torch.randn(2, 12, 7)
        for fusion in ["average", "gating", "attention"]:
            seed_everything(101)
            direct = ForecastModel(channels=4, kernels=[3, 7], horizon=4,
                                   fusion=fusion, zero_init_head=True)
            seed_everything(101)
            residual = ForecastModel(channels=4, kernels=[3, 7], horizon=4,
                                     fusion=fusion, forecast_mode="residual",
                                     zero_init_head=True)
            for name, value in direct.state_dict().items():
                torch.testing.assert_close(value, residual.state_dict()[name], rtol=0, atol=0)
            torch.testing.assert_close(direct(x), torch.zeros(2, 4), rtol=0, atol=0)
            torch.testing.assert_close(residual(x), x[:, -1, -1:].expand(-1, 4), rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in direct.parameters()),
                             sum(p.numel() for p in residual.parameters()))

    def test_sweep_preserves_main_budget_and_uses_validation(self):
        search = {"screening_budget": {"epochs": 1, "patience": 1, "seeds": [101]},
                  "candidates": [{"name": "small", "overrides": {"kernels": [3, 7]}},
                                 {"name": "wide", "overrides": {"kernels": [3, 9]}}]}
        prepared = prepare(self.csv, self.config)
        prepared[0]["test"] = None
        destination = self.root / "sweep"
        with patch("tka.experiment.prepare", return_value=prepared):
            summary = run_sweep(self.csv, self.config, search, destination)
        selected = json.loads((destination / "selected_config.json").read_text())
        selection = json.loads((destination / "selection.json").read_text())
        self.assertEqual(len(summary), 2)
        self.assertEqual(selected["seeds"], self.config["seeds"])
        self.assertEqual(selected["epochs"], self.config["epochs"])
        self.assertFalse(selection["test_evaluated"])
        self.assertEqual(selection["selected_setting"],
                         summary.sort_values("validation_mse").iloc[0].setting)

    def test_recent_pooling_preserves_information_lost_by_mean(self):
        features = torch.randn(2, 12, 4)
        reordered = features.flip(1)
        mean = ForecastModel(channels=4, kernels=[3, 7], horizon=4)
        recent = ForecastModel(channels=4, kernels=[3, 7], horizon=4,
                               temporal_pooling="mean_last")
        torch.testing.assert_close(mean.pool_features(features), mean.pool_features(reordered))
        self.assertFalse(torch.allclose(recent.pool_features(features), recent.pool_features(reordered)))
        for fusion in ["average", "gating", "attention"]:
            seed_everything(101)
            old = ForecastModel(channels=4, kernels=[3, 7], horizon=4, fusion=fusion)
            seed_everything(101)
            new = ForecastModel(channels=4, kernels=[3, 7], horizon=4,
                                fusion=fusion, temporal_pooling="mean_last")
            for name, value in old.state_dict().items():
                if not name.startswith("head."):
                    torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)
            prediction = new(torch.randn(2, 12, 7))
            prediction.square().mean().backward()
            self.assertEqual(tuple(prediction.shape), (2, 4))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in new.parameters()))

    def test_linear_selection_reproduction_and_test_guard(self):
        prepared = prepare(self.csv, self.config)
        prepared[0]["test"] = None
        destination = self.root / "linear"
        with patch("tka.linear.prepare", return_value=prepared):
            result = fit_linear(self.csv, self.config, [.1, 10.], destination)
        rechecked = evaluate_linear(destination, self.csv)
        self.assertEqual(rechecked, {key: result[key] for key in ["mse", "mae"]})
        with self.csv.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Dataset"):
            evaluate_linear(destination, self.csv)


if __name__ == "__main__":
    unittest.main()
