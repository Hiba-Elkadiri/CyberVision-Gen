"""Focused regression tests for the dataset-grounded plausibility validator."""
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from constraint_validator import validate_frame


class ConstraintValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        cls.features = json.loads(Path("data/splits/preprocessing_parameters.json").read_text(
            encoding="utf-8"))["selected_features"]

    def valid_row(self):
        row = {feature: 0.0 for feature in self.features}
        for col in ("Init_Win_bytes_forward", "Init_Win_bytes_backward"):
            if col in row:
                row[col] = -1.0
        if "Label" not in row:
            row["Label"] = "BENIGN"
        return row

    def test_zero_flow_with_documented_window_sentinels_is_valid(self):
        result = validate_frame(pd.DataFrame([self.valid_row()]), self.features)
        self.assertEqual(result.invalid_rows, 0)
        self.assertEqual(result.unresolved_sentinel_count, 0)

    def test_unresolved_flow_iat_min_is_reported_not_silently_repaired(self):
        row = self.valid_row()
        if "Flow IAT Min" in row:
            row["Flow IAT Min"] = -1.0
        result = validate_frame(pd.DataFrame([row]), self.features)
        self.assertEqual(result.invalid_rows, 0)
        self.assertGreater(result.unresolved_sentinel_count, 0)

    def test_tiny_float_roundoff_is_tolerated(self):
        row = self.valid_row()
        row["Flow Duration"] = -1e-12
        result = validate_frame(pd.DataFrame([row]), self.features)
        self.assertEqual(result.invalid_rows, 0)

    def test_real_violations_are_detected(self):
        mutations = [
            ("Flow Duration", -2.0, "nonnegative"),
            ("Destination Port", 70000.0, "bounds"),
            ("Total Fwd Packets", 1.5, "integer"),
            ("Fwd Packet Length Mean", 2.0, "ordered_min_mean_max"),
        ]
        for column, value, rule in mutations:
            with self.subTest(column=column):
                row = self.valid_row()
                row[column] = value
                result = validate_frame(pd.DataFrame([row]), self.features)
                self.assertEqual(result.invalid_rows, 1)
                self.assertTrue(((result.records.rule_type == rule) &
                                 (result.records.violation_count > 0)).any())

    def test_deterministic_relation_and_nonfinite_are_detected(self):
        row = self.valid_row()
        row["Fwd Header Length.1"] = 1.0
        row["Flow Bytes/s"] = np.inf
        result = validate_frame(pd.DataFrame([row]), self.features)
        self.assertEqual(result.invalid_rows, 1)
        self.assertTrue(((result.records.rule_type == "deterministic_relation") &
                         (result.records.violation_count > 0)).any())
        self.assertTrue(((result.records.rule_type == "nonfinite") &
                         (result.records.violation_count > 0)).any())

    def test_psh_flag_is_not_misclassified_as_binary(self):
        row = self.valid_row()
        row["Total Fwd Packets"] = 3
        row["Subflow Fwd Packets"] = 3
        row["Fwd PSH Flags"] = 2
        result = validate_frame(pd.DataFrame([row]), self.features)
        self.assertEqual(result.invalid_rows, 0)
        self.assertFalse((result.records.rule_type == "binary").any())


if __name__ == "__main__":
    unittest.main()
