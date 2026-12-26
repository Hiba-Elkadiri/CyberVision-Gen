"""Unit checks for Model B penalties; no training or data files are read."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import torch

from src.models.plausibility_penalties import PlausibilityPenalty
from src.evaluation.constraint_validator import validate_frame
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


class PlausibilityPenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        params = json.loads((ROOT / "data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
        cls.features = params["selected_features"]
        cls.mean = params["scaler_mean"]
        cls.scale = params["scaler_scale"]
        cls.schema = json.loads((ROOT / "configs/plausibility_constraints_v1.json").read_text(encoding="utf-8"))
        cls.penalty = PlausibilityPenalty(
            cls.features, cls.schema, cls.mean, cls.scale,
            {c: 1.0 for c in cls.features},
            {family: 1.0 for family in (
                "nonnegative", "integer", "bounds", "min_mean_max", "deterministic_equalities")},
            tau=0.1,
        )

    def raw_valid(self):
        row = {c: 0.0 for c in self.features}
        row["Init_Win_bytes_forward"] = -1.0
        row["Init_Win_bytes_backward"] = -1.0
        row["Flow IAT Min"] = -1.0
        return row

    def standardized(self, rows):
        raw = np.array([[row[c] for c in self.features] for row in rows], dtype=np.float64)
        mean = np.array([self.mean[c] for c in self.features], dtype=np.float64)
        scale = np.array([self.scale[c] for c in self.features], dtype=np.float64)
        return torch.tensor((raw - mean) / scale, dtype=torch.float64)

    def test_dimension_and_valid_artificial_row(self):
        row = self.raw_valid()
        z = self.standardized([row])
        self.assertEqual(tuple(z.shape), (1, 64))
        raw = self.penalty.to_original(z)
        self.assertEqual(tuple(raw.shape), (1, 64))
        losses, total = self.penalty.compute(z)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(all(torch.isfinite(value).all() for value in losses.values()))
        self.assertTrue(all(float(value.detach()) < 1e-8 for value in losses.values()))
        verdict = validate_frame(pd.DataFrame([row]), self.features)
        self.assertEqual(verdict.invalid_rows, 0)

    def test_each_family_responds_to_an_artificial_violation(self):
        cases = {
            "nonnegative": ("Flow Duration", -4.0),
            "integer": ("Total Fwd Packets", 1.25),
            "bounds": ("Destination Port", 70000.0),
            "min_mean_max": ("Fwd Packet Length Mean", 2.0),
            "deterministic_equalities": ("Fwd Header Length.1", 2.0),
        }
        for family, (feature, value) in cases.items():
            with self.subTest(family=family):
                row = self.raw_valid()
                if family == "min_mean_max":
                    row["Fwd Packet Length Min"] = 3.0
                    row["Fwd Packet Length Max"] = 4.0
                row[feature] = value
                losses, total = self.penalty.compute(self.standardized([row]))
                self.assertGreater(float(losses[family].detach()), 0.0)
                self.assertGreater(float(total.detach()), 0.0)
                self.assertEqual(validate_frame(pd.DataFrame([row]), self.features).invalid_rows, 1)

    def test_unresolved_sentinel_masks_only_incompatible_terms(self):
        row = self.raw_valid()
        # Sentinel is not penalized as negative; valid upper ordering remains.
        losses, _ = self.penalty.compute(self.standardized([row]))
        self.assertLess(float(losses["nonnegative"].detach()), 1e-8)
        self.assertLess(float(losses["min_mean_max"].detach()), 1e-8)

        # The same sentinel does not disable the unrelated mean <= max check.
        row["Flow IAT Mean"] = 10.0
        row["Flow IAT Max"] = 5.0
        row["Flow Duration"] = -3.0
        losses, total = self.penalty.compute(self.standardized([row]))
        self.assertGreater(float(losses["nonnegative"].detach()), 0.0)
        self.assertGreater(float(losses["min_mean_max"].detach()), 0.0)
        self.assertGreater(float(total.detach()), 0.0)

    def test_gradients_are_finite_and_nonzero_on_violations(self):
        row = self.raw_valid()
        row["Flow Duration"] = -4.0
        row["Total Fwd Packets"] = 1.25
        row["Destination Port"] = 70000.0
        row["Fwd Packet Length Min"] = 3.0
        row["Fwd Packet Length Mean"] = 2.0
        row["Fwd Packet Length Max"] = 4.0
        row["Fwd Header Length.1"] = 2.0
        z = self.standardized([row]).requires_grad_(True)
        _, total = self.penalty.compute(z)
        total.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.norm()), 0.0)


if __name__ == "__main__":
    unittest.main()
