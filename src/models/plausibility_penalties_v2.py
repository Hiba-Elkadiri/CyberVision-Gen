"""Differentiable B v2 penalties; all inputs are standardized, validation uses native units."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.evaluation.constraint_validator_v2 import validate_frame_v2


FAMILIES_V2 = ("nonnegative", "integer", "bounds", "min_mean_max", "event_count_upper_bounds")


def load_schema_v2(path: Path) -> dict:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if schema.get("schema_version") not in {"2.0.1-proposed", "2.0.2-proposed"}:
        raise ValueError("Expected the corrected B v2.0.1/v2.2 proposed schema.")
    profile = schema["feature_profile"]
    features = profile["model_features_v2"]
    typed = profile["feature_types"]
    if len(features) != 61 or len(set(features)) != 61:
        raise ValueError("The B v2 feature profile must contain 61 unique columns.")
    if set(typed["continuous"]) | set(typed["integer_valued"]) != set(features):
        raise ValueError("Continuous and integer types must partition the 61 features.")
    if set(typed["continuous"]) & set(typed["integer_valued"]):
        raise ValueError("Feature type overlap.")
    if typed["binary"]:
        raise ValueError("No strict binary feature is selected in this profile.")
    if not set(profile["unit_by_feature"]) == set(features):
        raise ValueError("Every model feature needs a documented unit.")
    return schema


def standardized_to_original(z: torch.Tensor, mean: torch.Tensor,
                             scale: torch.Tensor) -> torch.Tensor:
    if z.ndim != 2 or z.shape[1] != mean.numel() or scale.numel() != mean.numel():
        raise ValueError("Feature dimension/order does not match scaler parameters.")
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite standardized values.")
    return z.to(torch.float64) * scale.to(torch.float64) + mean.to(torch.float64)


def integer_distance_huber(x_native: torch.Tensor, scale: torch.Tensor,
                           quantum: torch.Tensor, tau: float) -> torch.Tensor:
    """Alternative, diagnostic-only distance loss with detached nearest-integer branch."""
    if tau <= 0:
        raise ValueError("tau must be positive.")
    q = quantum.to(torch.float64)
    unit = x_native.to(torch.float64) / q
    nearest = torch.round(unit).detach()
    distance = torch.abs(unit - nearest)
    r = torch.clamp(scale.to(torch.float64) / q, min=1e-6)
    normalized = distance / r
    return F.huber_loss(normalized, torch.zeros_like(normalized), delta=tau, reduction="none")


class PlausibilityPenaltyV2(nn.Module):
    def __init__(self, schema: dict, scaler_mean: Mapping[str, float],
                 scaler_scale: Mapping[str, float], robust_scales: Mapping[str, float],
                 weights: Mapping[str, float], enabled: Mapping[str, bool] | None = None,
                 tau: float = 0.1, integer_gradient_floor: float = 0.1):
        super().__init__()
        if tau <= 0 or integer_gradient_floor <= 0:
            raise ValueError("tau and integer_gradient_floor must be positive.")
        self.schema = schema
        self.features = list(schema["feature_profile"]["model_features_v2"])
        self.index = {f: i for i, f in enumerate(self.features)}
        self.weights = {f: float(weights.get(f, 0.0)) for f in FAMILIES_V2}
        self.enabled = {f: bool((enabled or {}).get(f, True)) for f in FAMILIES_V2}
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("Penalty weights cannot be negative.")
        self.tau = float(tau)
        self.integer_gradient_floor = float(integer_gradient_floor)
        self.register_buffer("scaler_mean", torch.tensor([scaler_mean[f] for f in self.features], dtype=torch.float64))
        self.register_buffer("scaler_scale", torch.tensor([max(float(scaler_scale[f]), 1e-12) for f in self.features], dtype=torch.float64))
        self.register_buffer("robust_scale", torch.tensor([max(float(robust_scales[f]), 1e-12) for f in self.features], dtype=torch.float64))
        self.integer = list(schema["feature_profile"]["feature_types"]["integer_valued"])
        self.nonnegative = list(schema["rules"]["hard"]["nonnegative_features"])
        self.bounds = schema["rules"]["hard"]["bounds"]
        self.init_bounds = schema["rules"]["hard"]["documented_sentinel_bounds"]
        self.triples = list(schema["rules"]["hard"]["ordered_min_mean_max"])
        self.triples.append(schema["rules"]["conditional"]["Flow_IAT_min_mean_max"]["triple"])
        self.event_rules = list(schema["rules"]["hard"].get("event_count_upper_bounds", []))
        self.audit_event_rules = list(
            schema["rules"].get("audit_only", {}).get("event_count_upper_bounds", []))
        if not self.event_rules and self.weights["event_count_upper_bounds"] != 0.0:
            raise ValueError(
                "event_count_upper_bounds is audit-only in this schema and must have weight 0.0.")
        self.sentinel = schema["rules"]["conditional"]["Flow_IAT_Min_unresolved_sentinel"]
        self.init_sentinels = schema["rules"]["conditional"]["init_window_sentinels"]
        self.quanta = {f: float(schema["feature_profile"]["integer_quantum_native_units"][f]) for f in self.integer}

    def _rho(self, v: torch.Tensor) -> torch.Tensor:
        t = self.tau
        smooth = t * F.softplus(v / t) - t * 0.6931471805599453
        return F.relu(smooth).square()

    @staticmethod
    def _mean(terms: list[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        return torch.cat([t.reshape(-1) for t in terms]).mean() if terms else reference.sum() * 0.0

    def original(self, z: torch.Tensor) -> torch.Tensor:
        return standardized_to_original(z, self.scaler_mean, self.scaler_scale)

    def compute(self, z: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        raw = self.original(z)
        losses: dict[str, torch.Tensor] = {}
        weighted: dict[str, torch.Tensor] = {}

        nn_terms = []
        for f in self.nonnegative:
            j = self.index[f]
            nn_terms.append(self._rho(-raw[:, j] / self.robust_scale[j]))
        losses["nonnegative"] = self._mean(nn_terms, raw)

        int_terms = []
        for f in self.integer:
            j = self.index[f]
            q = self.quanta[f]
            frac = torch.remainder(raw[:, j] / q, 1.0)
            r = torch.clamp(self.scaler_scale[j] / q, min=self.integer_gradient_floor)
            int_terms.append(torch.sin(torch.pi * frac).square() / r)
        losses["integer"] = self._mean(int_terms, raw)

        bound_terms = []
        for f, pair in self.bounds.items():
            j = self.index[f]
            lo, hi = map(float, pair)
            q = self.robust_scale[j]
            bound_terms.extend((self._rho((lo - raw[:, j]) / q), self._rho((raw[:, j] - hi) / q)))
        for f, spec in self.init_bounds.items():
            j = self.index[f]
            sent = float(spec["allowed_values_or_range"][0])
            lo, hi = map(float, spec["allowed_values_or_range"][1])
            value = raw[:, j]
            mask = (value - sent).abs() > (1e-6 + 1e-9 * torch.maximum(torch.ones_like(value), value.abs()))
            if mask.any():
                q = self.robust_scale[j]
                bound_terms.extend((self._rho((lo - value[mask]) / q), self._rho((value[mask] - hi) / q)))
        losses["bounds"] = self._mean(bound_terms, raw)

        order_terms = []
        sentinel_j = self.index[self.sentinel["feature"]]
        sent_value = float(self.sentinel["value"])
        sentinel_tol = 1e-6 + 1e-9 * torch.maximum(torch.ones_like(raw[:, sentinel_j]), raw[:, sentinel_j].abs())
        sentinel_mask = (raw[:, sentinel_j] - sent_value).abs() <= sentinel_tol
        for low, mean, high in self.triples:
            a, m, b = (raw[:, self.index[f]] for f in (low, mean, high))
            q = torch.stack([self.robust_scale[self.index[f]] for f in (low, mean, high)]).max()
            low_mask = ~sentinel_mask if low == self.sentinel["feature"] else torch.ones_like(a, dtype=torch.bool)
            if low_mask.any():
                order_terms.append(self._rho((a[low_mask] - m[low_mask]) / q))
            order_terms.append(self._rho((m - b) / q))
        losses["min_mean_max"] = self._mean(order_terms, raw)

        count_terms = []
        for rule in self.event_rules:
            count = rule["count"]
            upper_fields = [f.strip() for f in rule["upper"].split("+")]
            upper = sum((raw[:, self.index[f]] for f in upper_fields), torch.zeros_like(raw[:, 0]))
            q = torch.stack([self.robust_scale[self.index[f]] for f in [count] + upper_fields]).max()
            count_terms.append(self._rho((raw[:, self.index[count]] - upper) / q))
        losses["event_count_upper_bounds"] = self._mean(count_terms, raw)

        total = raw.sum() * 0.0
        for family, value in losses.items():
            weight = self.weights[family] if self.enabled[family] else 0.0
            weighted[family] = value * weight
            total = total + weighted[family]
        return losses, weighted, total

    @torch.no_grad()
    def audit(self, z: torch.Tensor, labels: list[str] | None = None) -> dict:
        raw = self.original(z).cpu().numpy()
        frame = __import__("pandas").DataFrame(raw, columns=self.features)
        if labels is not None:
            frame["Label"] = labels
        result = validate_frame_v2(frame, self.schema)
        hard = result.records[result.records["hard_constraint"]]
        monitors = result.records[~result.records["hard_constraint"]]
        by_class = result.records[(result.records.group != "__all__") & result.records.hard_constraint]
        class_rules = (by_class.groupby(["group", "variable_or_relation"]).violation_count.sum()
                       .rename_axis(index=["class", "rule"]).reset_index())
        per_class = {}
        for label, group in class_rules.groupby("class", sort=True):
            per_class[str(label)] = {str(row.rule): int(row.violation_count)
                                     for row in group.itertuples(index=False)}
        return {
            "invalid_row_rate": result.invalid_rate,
            "invalid_rows": result.invalid_rows,
            "unresolved_sentinel_count": result.unresolved_sentinel_count,
            "violations_by_hard_rule": hard.groupby("variable_or_relation").violation_count.sum().to_dict(),
            "monitors": monitors.groupby("variable_or_relation").unresolved_sentinel_count.sum().to_dict(),
            "violations_by_class_and_hard_rule": per_class,
        }
