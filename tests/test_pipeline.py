"""Check scientific failure modes rather than only script execution."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from demo import synthetic_frame
from evaluate import evaluate_checkpoint
from tka.data import prepare, split_bounds, TARGET
from tka.experiment import run_experiment
from tka.model import ForecastModel
from tka.reproducibility import seed_everything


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


if __name__ == "__main__":
    unittest.main()
