"""Regression checks for calibrated forecasts and chronological weight selection."""
import unittest

import numpy as np

from tka.cli.calibrate import Forecasts, fit_weight
from tka.experiment import calibrate_forecast


class CalibrationChecks(unittest.TestCase):
    def test_endpoints_and_shared_weight(self):
        last = np.array([[1.], [3.]])
        predicted = np.array([[1.e-20, 10.], [-5., 4.]])
        np.testing.assert_array_equal(calibrate_forecast(predicted, last, 0.),
                                      np.broadcast_to(last, predicted.shape))
        np.testing.assert_array_equal(calibrate_forecast(predicted, last, 1.), predicted)
        np.testing.assert_allclose(calibrate_forecast(predicted, last, .5), (last + predicted) / 2)
        for weight in [-.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                calibrate_forecast(predicted, last, weight)

    def test_selection_uses_all_models_and_only_complete_early_targets(self):
        origins = np.arange(10, 25)
        target = np.full((15, 2), 2.)
        models = {("average", 1): np.full_like(target, 2.),
                  ("attention", 1): np.full_like(target, 4.)}
        data = Forecasts({"horizon": 2, "fusions": ["average", "attention"], "seeds": [1]},
                         {"bounds": {"val": [10, 26]}, "sha256": "example"},
                         origins, target, np.zeros_like(target), models)
        # The crossing origin and every later target favor weight zero.
        target[origins + 2 > 18] = 0.
        selected, later = fit_weight(data)
        self.assertEqual(selected["correction_weight"], .5)
        self.assertEqual(selected["fit_origins"], 7)
        self.assertEqual(selected["excluded_crossing_origins"], 1)
        np.testing.assert_array_equal(origins[later], np.arange(18, 25))
        self.assertEqual([row["mse"] for row in selected["trials"]],
                         [4., 1.625, .5, .625, 2.])
