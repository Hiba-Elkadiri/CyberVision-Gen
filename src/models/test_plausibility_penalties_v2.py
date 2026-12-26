"""Artificial-fixture tests for the independent B v2 validator and penalties."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_v2 import CriticV2, GeneratorV2
from src.models.plausibility_penalties_v2 import (
    FAMILIES_V2, PlausibilityPenaltyV2, integer_distance_huber,
    load_schema_v2, standardized_to_original,
)


class Bv2Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = load_schema_v2(ROOT / "configs/plausibility_constraints_v2_2_proposed.json")
        cls.features = cls.schema["feature_profile"]["model_features_v2"]
        cls.mean = {f: 0.0 for f in cls.features}
        cls.scale = {f: 1.0 for f in cls.features}
        cls.robust = {f: 1.0 for f in cls.features}
        cls.weights = {f: 1.0 for f in FAMILIES_V2}
        cls.weights["event_count_upper_bounds"] = 0.0
        cls.enabled = {f: True for f in FAMILIES_V2}
        cls.penalty = PlausibilityPenaltyV2(
            cls.schema, cls.mean, cls.scale, cls.robust, cls.weights, cls.enabled,
            tau=0.1, integer_gradient_floor=0.1,
        )

    def valid_row(self):
        row = {f: 0.0 for f in self.features}
        row.update({
            "Destination Port": 80.0,
            "Flow IAT Min": 1.0, "Flow IAT Mean": 2.0, "Flow IAT Max": 3.0,
            "Fwd Packet Length Min": 1.0, "Fwd Packet Length Mean": 2.0,
            "Fwd Packet Length Max": 3.0,
            "Bwd Packet Length Min": 1.0, "Bwd Packet Length Mean": 2.0,
            "Bwd Packet Length Max": 3.0,
            "Min Packet Length": 1.0, "Packet Length Mean": 2.0, "Max Packet Length": 3.0,
            "Fwd IAT Min": 1.0, "Fwd IAT Mean": 2.0, "Fwd IAT Max": 3.0,
            "Bwd IAT Min": 1.0, "Bwd IAT Mean": 2.0, "Bwd IAT Max": 3.0,
            "Active Min": 1.0, "Active Mean": 2.0, "Active Max": 3.0,
            "Idle Min": 1.0, "Idle Mean": 2.0, "Idle Max": 3.0,
            "Init_Win_bytes_forward": 0.0, "Init_Win_bytes_backward": 0.0,
        })
        return row

    def penalty_for(self, means=None, scales=None, robust=None, weights=None, enabled=None):
        return PlausibilityPenaltyV2(
            self.schema, means or self.mean, scales or self.scale, robust or self.robust,
            weights or self.weights, enabled or self.enabled, tau=0.1,
            integer_gradient_floor=0.1,
        )

    def test_int_01_integer_lattice_and_negative_integer(self):
        p = self.penalty_for()
        z = torch.tensor([[0.0] * 61], dtype=torch.float32)
        idx = p.index["Total Fwd Packets"]
        # Test the standalone per-variable periodic value at exact integer lattice points.
        x = torch.tensor([-1.0, 0.0, 3.0], dtype=torch.float64)
        frac = torch.remainder(x, 1.0)
        self.assertTrue(torch.equal(torch.sin(torch.pi * frac).square(), torch.zeros_like(x)))
        row = self.valid_row()
        row["Flow IAT Min"] = -1.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(result.invalid_rows, 0)
        self.assertEqual(result.unresolved_sentinel_count, 1)
        self.assertIn("Total Fwd Packets", p.index)
        self.assertEqual(z.shape[1], 61)

    def test_int_02_periodic_points_and_stationary_gradients(self):
        p = self.penalty_for()
        j = p.index["Total Fwd Packets"]
        vals = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
        z = torch.zeros((3, 61), dtype=torch.float32)
        z[:, j] = vals
        z.requires_grad_()
        losses, _, _ = p.compute(z)
        grad = torch.autograd.grad(losses["integer"], z)[0][:, j]
        self.assertTrue(torch.all(losses["integer"] > 0))
        self.assertGreater(abs(float(grad[0])), 0.0)
        self.assertAlmostEqual(float(grad[1]), 0.0, places=6)
        self.assertGreater(abs(float(grad[2])), 0.0)

    def test_int_03_gradient_bound_independent_of_inverse_scale(self):
        norms = []
        jname = "Total Fwd Packets"
        for scale_value in (1.0, 1e3, 1e8):
            scales = dict(self.scale)
            scales[jname] = scale_value
            p = self.penalty_for(scales=scales)
            j = p.index[jname]
            z = torch.zeros((1, 61), dtype=torch.float64, requires_grad=True)
            with torch.no_grad():
                z[0, j] = 0.25 / scale_value
            losses, _, _ = p.compute(z)
            grad = torch.autograd.grad(losses["integer"], z)[0][0, j]
            self.assertTrue(torch.isfinite(grad))
            norms.append(abs(float(grad)))
        self.assertLess(max(norms) - min(norms), 1e-8)
        self.assertLessEqual(max(norms), np.pi / len(self.schema["feature_profile"]["feature_types"]["integer_valued"]) + 1e-8)

    def test_int_04_continuous_features_excluded(self):
        p = self.penalty_for()
        z = torch.zeros((1, 61), dtype=torch.float32)
        j = p.index["Average Packet Size"]
        z[0, j] = 0.37
        before = p.compute(z)[0]["integer"].detach().item()
        # Continuous-only changes must not alter the integer-family loss.
        z[0, j] = 0.89
        after = p.compute(z)[0]["integer"].detach().item()
        self.assertEqual(before, after)

    def test_int_05_distance_alternative_is_finite_and_piecewise(self):
        x = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64, requires_grad=True)
        values = integer_distance_huber(x, torch.ones_like(x), torch.ones_like(x), tau=0.1)
        grad = torch.autograd.grad(values.sum(), x)[0]
        self.assertEqual(float(values[0].detach()), 0.0)
        self.assertEqual(float(values[-1].detach()), 0.0)
        self.assertTrue((values[1:4] > 0).all())
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(abs(float(grad[1])), 0.0)
        # At the half-integer branch tie the derivative is one-sided/piecewise; only finiteness is required.

    def test_unit_01_inverse_scaler_once(self):
        mean = torch.tensor([4.0, -2.0], dtype=torch.float64)
        scale = torch.tensor([3.0, 5.0], dtype=torch.float64)
        x = torch.tensor([[10.0, 8.0]], dtype=torch.float64)
        z = (x - mean) / scale
        restored = standardized_to_original(z, mean, scale)
        self.assertTrue(torch.allclose(restored, x, atol=1e-12, rtol=0.0))

    def test_unit_02_second_inverse_is_not_identity(self):
        mean = torch.tensor([4.0], dtype=torch.float64)
        scale = torch.tensor([3.0], dtype=torch.float64)
        x = torch.tensor([[10.0]], dtype=torch.float64)
        z = (x - mean) / scale
        once = standardized_to_original(z, mean, scale)
        twice = standardized_to_original(once, mean, scale)
        self.assertAlmostEqual(float(once[0, 0]), 10.0)
        self.assertNotAlmostEqual(float(twice[0, 0]), 10.0)

    def test_port_01_bounds(self):
        rows = []
        for port in (0.0, 65535.0, -1.0, 65536.0):
            row = self.valid_row()
            row["Destination Port"] = port
            rows.append(row)
        result = validate_frame_v2(pd.DataFrame(rows), self.schema)
        bounds = result.records[(result.records.group == "__all__") &
                                (result.records.rule_type == "bounds") &
                                (result.records.variable_or_relation == "Destination Port")]
        self.assertEqual(int(bounds.violation_count.iloc[0]), 2)

    def test_sent_01_init_window_sentinel_local_mask(self):
        rows = []
        for val in (-1.0, 0.0, 65535.0, -2.0, 65536.0):
            row = self.valid_row()
            row["Init_Win_bytes_forward"] = val
            rows.append(row)
        result = validate_frame_v2(pd.DataFrame(rows), self.schema)
        self.assertEqual(result.invalid_rows, 2)
        init_integer = result.records[(result.records.group == "__all__") &
                                      (result.records.rule_type == "integer") &
                                      (result.records.variable_or_relation == "Init_Win_bytes_forward")]
        self.assertEqual(int(init_integer.violation_count.iloc[0]), 0)

    def test_sent_02_only_incompatible_flow_iat_terms_masked(self):
        row = self.valid_row()
        row["Flow IAT Min"], row["Flow IAT Mean"], row["Flow IAT Max"] = -1.0, 0.0, 10.0
        row["Destination Port"] = 65536.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(result.unresolved_sentinel_count, 1)
        self.assertEqual(result.invalid_rows, 1)
        records = result.records[result.records.group == "__all__"]
        nonnegative = records[records.rule_type == "nonnegative_unresolved_sentinel"]
        order = records[(records.rule_type == "ordered_min_mean_max") &
                        records.variable_or_relation.str.startswith("Flow IAT Min")]
        self.assertEqual(int(nonnegative.violation_count.sum()), 0)
        self.assertEqual(int(order.violation_count.sum()), 0)
        self.assertGreater(int(records[records.rule_type == "bounds"].violation_count.sum()), 0)

    def test_sent_03_upper_flow_iat_constraint_remains_active(self):
        row = self.valid_row()
        row["Flow IAT Min"], row["Flow IAT Mean"], row["Flow IAT Max"] = -1.0, 11.0, 10.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        order = result.records[(result.records.group == "__all__") &
                               (result.records.rule_type == "ordered_min_mean_max") &
                               result.records.variable_or_relation.str.startswith("Flow IAT Min")]
        self.assertEqual(int(order.violation_count.iloc[0]), 1)

    def test_ord_01_order_constraints(self):
        row = self.valid_row()
        self.assertEqual(validate_frame_v2(pd.DataFrame([row]), self.schema).invalid_rows, 0)
        row["Fwd Packet Length Mean"] = 0.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(result.invalid_rows, 1)
        self.assertGreater(int(result.records[(result.records.group == "__all__") &
                                               (result.records.rule_type == "ordered_min_mean_max")].violation_count.sum()), 0)

    def test_count_01_candidate_event_counts_are_audit_only(self):
        row = self.valid_row()
        row["Total Fwd Packets"] = 2.0
        row["Fwd PSH Flags"] = 2.0
        row["SYN Flag Count"] = 0.0
        row["PSH Flag Count"] = 0.0
        row["URG Flag Count"] = 0.0
        self.assertEqual(validate_frame_v2(pd.DataFrame([row]), self.schema).invalid_rows, 0)
        row["Fwd PSH Flags"] = 3.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(result.invalid_rows, 0)
        audit = result.records[result.records.rule_type == "audit_event_count_upper_bound"]
        self.assertFalse(bool(audit.hard_constraint.any()))
        self.assertGreater(int(audit.violation_count.sum()), 0)

    def test_alias_01_schema_aliases_are_not_model_features(self):
        dropped = set(self.schema["feature_profile"]["excluded_aliases"])
        self.assertTrue(dropped.isdisjoint(self.features))
        self.assertEqual(len(dropped), 3)
        self.assertEqual(self.schema["rules"]["hard"]["deterministic_equalities_on_free_outputs"], [])

    def test_sub_01_subflow_difference_is_monitor_only(self):
        row = self.valid_row()
        row["Subflow Fwd Packets"] = 2.0
        row["Total Fwd Packets"] = 8.0
        result = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(result.invalid_rows, 0)
        monitor = result.records[(result.records.rule_type == "empirical_relation_monitor") &
                                 (result.records.variable_or_relation.str.startswith("Subflow Fwd Packets"))]
        self.assertFalse(bool(monitor.hard_constraint.any()))
        self.assertGreater(int(monitor.violation_count.sum()), 0)

    def test_downup_01_ratio_integer_policy(self):
        rows = []
        for ratio in (0.0, 1.0, 156.0, 1.5):
            row = self.valid_row()
            row["Down/Up Ratio"] = ratio
            rows.append(row)
        result = validate_frame_v2(pd.DataFrame(rows), self.schema)
        integer = result.records[(result.records.group == "__all__") &
                                 (result.records.rule_type == "integer") &
                                 (result.records.variable_or_relation == "Down/Up Ratio")]
        self.assertEqual(int(integer.violation_count.iloc[0]), 1)

    def test_model_dimensions_and_disabled_weight(self):
        g = GeneratorV2(64, 12, 61, 32, 256)
        c = CriticV2(12, 61, 32, 256)
        noise = torch.zeros((4, 64))
        labels = torch.tensor([0, 1, 2, 3])
        out = g(noise, labels)
        self.assertEqual(tuple(out.shape), (4, 61))
        self.assertEqual(tuple(c(out, labels).shape), (4,))
        disabled = dict(self.enabled)
        disabled["integer"] = False
        p = self.penalty_for(enabled=disabled)
        z = torch.full((1, 61), 0.5, dtype=torch.float32, requires_grad=True)
        losses, weighted, total = p.compute(z)
        self.assertGreater(float(losses["integer"].detach()), 0.0)
        self.assertEqual(float(weighted["integer"].detach()), 0.0)
        self.assertTrue(torch.isfinite(total))

    def test_audit_only_counter_rules_never_enter_penalty_loss(self):
        p = self.penalty_for()
        row = self.valid_row()
        row["Total Fwd Packets"] = 1.0
        row["Fwd PSH Flags"] = 2.0
        z = torch.tensor([[row[f] for f in self.features]], dtype=torch.float32, requires_grad=True)
        losses, weighted, total = p.compute(z)
        self.assertEqual(float(losses["event_count_upper_bounds"].detach()), 0.0)
        self.assertEqual(float(weighted["event_count_upper_bounds"].detach()), 0.0)
        expected_total = sum(v for k, v in weighted.items()
                             if k != "event_count_upper_bounds")
        self.assertAlmostEqual(float(total.detach()), float(expected_total.detach()), places=7)
        audit = validate_frame_v2(pd.DataFrame([row]), self.schema)
        self.assertEqual(audit.invalid_rows, 0)
        self.assertTrue((audit.records.rule_type == "audit_event_count_upper_bound").any())

    def test_audit_only_counter_rules_reject_nonzero_loss_weight(self):
        weights = dict(self.weights)
        weights["event_count_upper_bounds"] = 0.5
        with self.assertRaisesRegex(ValueError, "audit-only"):
            self.penalty_for(weights=weights)

    def test_schema_order_and_unit_conversion(self):
        self.assertEqual(self.features, list(self.schema["feature_profile"]["model_features_v2"]))
        self.assertEqual(len(self.schema["feature_profile"]["unit_by_feature"]), 61)
        z = torch.zeros((2, 61), dtype=torch.float64)
        x = self.penalty.original(z)
        result = validate_frame_v2(pd.DataFrame(x.numpy(), columns=self.features), self.schema)
        self.assertEqual(result.rows, 2)

    def test_penalty_gradients_finite_and_stationary_points_expected(self):
        p = self.penalty_for()
        z = torch.zeros((3, 61), dtype=torch.float64, requires_grad=True)
        j = p.index["Total Fwd Packets"]
        with torch.no_grad():
            z[:, j] = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
        losses, weighted, total = p.compute(z)
        grad = torch.autograd.grad(total, z)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad[0, j].abs()), 0.0)
        self.assertAlmostEqual(float(grad[1, j]), 0.0, places=6)
        self.assertGreater(float(grad[2, j].abs()), 0.0)
        self.assertTrue(all(torch.isfinite(v) for v in list(losses.values()) + list(weighted.values())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
