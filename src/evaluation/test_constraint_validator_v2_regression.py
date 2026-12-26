"""Strict B v2 validator regression fixtures (no project data access)."""
import json
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.constraint_validator_v2 import validate_frame_v2


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "configs/plausibility_constraints_v2_2_proposed.json").read_text(encoding="utf-8"))
FEATURES = SCHEMA["feature_profile"]["model_features_v2"]


def valid_native_row():
    row = {name: 0.0 for name in FEATURES}
    row["Label"] = "fixture"
    for name in SCHEMA["rules"]["conditional"]["init_window_sentinels"]["features"]:
        row[name] = -1.0
    return row


class StrictValidatorRegressionFixtures(unittest.TestCase):
    def validate(self, row):
        return validate_frame_v2(pd.DataFrame([row]), SCHEMA)

    def test_positive_native_row_and_window_sentinels(self):
        self.assertEqual(self.validate(valid_native_row()).invalid_rows, 0)

    def test_negative_real_noninteger_not_roundoff(self):
        row = valid_native_row()
        row["Total Fwd Packets"] = 1.25
        result = self.validate(row)
        self.assertEqual(result.invalid_rows, 1)
        hit = result.records[(result.records.rule_type == "integer") &
                             (result.records.variable_or_relation == "Total Fwd Packets")]
        self.assertEqual(int(hit.violation_count.max()), 1)

    def test_negative_out_of_bounds_port(self):
        row = valid_native_row()
        row["Destination Port"] = 65536.0
        result = self.validate(row)
        self.assertEqual(result.invalid_rows, 1)
        self.assertTrue(((result.records.rule_type == "bounds") &
                         (result.records.variable_or_relation == "Destination Port") &
                         (result.records.violation_count > 0)).any())

    def test_negative_order_violation(self):
        row = valid_native_row()
        row.update({"Idle Min": 2.0, "Idle Mean": 1.0, "Idle Max": 3.0})
        result = self.validate(row)
        self.assertEqual(result.invalid_rows, 1)
        self.assertTrue(((result.records.rule_type == "ordered_min_mean_max") &
                         (result.records.variable_or_relation == "Idle Min <= Idle Mean <= Idle Max") &
                         (result.records.violation_count > 0)).any())

    def test_flow_iat_min_sentinel_is_retained_as_unresolved(self):
        row = valid_native_row()
        row["Flow IAT Min"] = -1.0
        result = self.validate(row)
        self.assertEqual(result.invalid_rows, 0)
        self.assertEqual(result.unresolved_sentinel_count, 1)
        self.assertEqual(row["Flow IAT Min"], -1.0)

    def test_candidate_counter_violation_is_audit_only(self):
        row = valid_native_row()
        row["Total Fwd Packets"] = 1.0
        row["Fwd PSH Flags"] = 2.0
        result = self.validate(row)
        self.assertEqual(result.invalid_rows, 0)
        audit = result.records[(result.records.rule_type == "audit_event_count_upper_bound") &
                               (result.records.variable_or_relation ==
                                "Fwd PSH Flags <= Total Fwd Packets")]
        self.assertEqual(int(audit.violation_count.max()), 1)
        self.assertFalse(bool(audit.hard_constraint.any()))


if __name__ == "__main__":
    unittest.main()

