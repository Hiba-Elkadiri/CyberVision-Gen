"""Differentiable, train-schema-driven plausibility penalties for Model B."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
import torch.nn.functional as F


FAMILIES = ("nonnegative", "integer", "bounds", "min_mean_max", "deterministic_equalities")


def load_schema(path: Path) -> dict:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if schema.get("schema_version") != "1.0.0":
        raise ValueError("Version de schéma de plausibilité non prise en charge.")
    return schema


def robust_scales_from_standardized_train(
    standardized_rows, features: list[str], scaler_mean: Mapping[str, float],
    scaler_scale: Mapping[str, float], std_floor_fraction: float = 0.1,
) -> dict[str, float]:
    """Estimate robust scales on a training-only sample, in original units."""
    import numpy as np

    z = np.asarray(standardized_rows, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != len(features) or not np.isfinite(z).all():
        raise ValueError("Échantillon train invalide pour calculer les échelles robustes.")
    mean = np.asarray([scaler_mean[c] for c in features], dtype=np.float64)
    scale = np.asarray([scaler_scale[c] for c in features], dtype=np.float64)
    raw = z * scale + mean
    if std_floor_fraction < 0:
        raise ValueError("std_floor_fraction ne peut pas être négatif.")
    q: dict[str, float] = {}
    for j, feature in enumerate(features):
        col = raw[:, j]
        col = col[np.isfinite(col)]
        if not len(col):
            raise ValueError(f"Aucune observation finie du train pour {feature}.")
        iqr = float(np.quantile(col, 0.75) - np.quantile(col, 0.25))
        std = float(np.std(col))
        floor = std_floor_fraction * std
        q[feature] = max(iqr, floor, 1e-12) if (iqr > 0 or std > 0) else 1.0
    return q


class PlausibilityPenalty(nn.Module):
    """Compute dimensionless generator penalties in original feature units.

    The unresolved Flow IAT Min=-1 sentinel masks only penalties whose
    semantics depend on that value: its non-negativity and its lower-bound
    comparison with Flow IAT Mean. Other features and the upper order
    comparison Flow IAT Mean <= Flow IAT Max remain active for that row.
    """

    def __init__(self, features: list[str], schema: dict,
                 scaler_mean: Mapping[str, float], scaler_scale: Mapping[str, float],
                 robust_scales: Mapping[str, float], weights: Mapping[str, float],
                 enabled: Mapping[str, bool] | None = None, tau: float = 0.1):
        super().__init__()
        if tau <= 0:
            raise ValueError("tau doit être strictement positif.")
        if len(set(features)) != len(features):
            raise ValueError("La liste de features contient des doublons.")
        self.features = list(features)
        self.index = {c: i for i, c in enumerate(features)}
        self.schema = schema
        self.tau = float(tau)
        self.weights = {name: float(weights.get(name, 0.0)) for name in FAMILIES}
        self.enabled = {name: bool((enabled or {}).get(name, True)) for name in FAMILIES}
        if any(v < 0 for v in self.weights.values()):
            raise ValueError("Les poids de pénalité doivent être positifs ou nuls.")

        self.register_buffer("scaler_mean", torch.tensor(
            [scaler_mean[c] for c in features], dtype=torch.float64))
        self.register_buffer("scaler_scale", torch.tensor(
            [scaler_scale[c] for c in features], dtype=torch.float64))
        self.register_buffer("robust_scale", torch.tensor(
            [max(float(robust_scales[c]), 1e-12) for c in features], dtype=torch.float64))

        self.nonnegative = [c for c in schema["nonnegative_features"] if c in self.index]
        self.integer = [c for c in schema["integer_valued_features"] if c in self.index]
        self.binary = [c for c in schema.get("binary_features", []) if c in self.index]
        self.bounds = schema["hard_validation_rules"]["bounds"]
        self.bounds_with_sentinel = schema["sentinels"]["documented_allowed"]
        self.unresolved = schema["sentinels"]["unresolved"]
        self.triples = [tuple(t) for t in schema["hard_validation_rules"]["ordered_min_mean_max"]]
        self.equalities = [tuple(p) for p in schema["hard_validation_rules"][
            "deterministic_equalities_confirmed_on_prepared_train"]]

    def to_original(self, standardized: torch.Tensor) -> torch.Tensor:
        if standardized.ndim != 2 or standardized.shape[1] != len(self.features):
            raise ValueError(f"Sortie attendue [batch,{len(self.features)}], reçue {tuple(standardized.shape)}")
        if not torch.isfinite(standardized).all():
            raise ValueError("La sortie standardisée contient NaN ou Inf.")
        return standardized.to(torch.float64) * self.scaler_scale + self.scaler_mean

    def _rho(self, violation: torch.Tensor) -> torch.Tensor:
        t = self.tau
        smooth = t * F.softplus(violation / t) - t * 0.6931471805599453
        return F.relu(smooth).square()

    def _mean_or_zero(self, pieces: list[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        return torch.cat([p.reshape(-1) for p in pieces]).mean() if pieces else reference.sum() * 0.0

    def compute(self, standardized: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        raw = self.to_original(standardized)
        ref = raw
        losses: dict[str, torch.Tensor] = {}

        # Non-negativity: exception mask is per cell, never per row.
        nonneg_terms = []
        unresolved_name, unresolved_spec = next(iter(self.unresolved.items()))
        sent_value = float(unresolved_spec["value"])
        sentinel_j = self.index.get(unresolved_name)
        sentinel_mask = None
        if sentinel_j is not None:
            tol = 1e-6 + 1e-9 * torch.maximum(torch.ones_like(raw[:, sentinel_j]), raw[:, sentinel_j].abs())
            sentinel_mask = (raw[:, sentinel_j] - sent_value).abs() <= tol
        for col in self.nonnegative:
            j = self.index[col]
            value = raw[:, j]
            mask = torch.ones_like(value, dtype=torch.bool)
            if col in self.bounds_with_sentinel:
                sentinel = float(self.bounds_with_sentinel[col]["value"])
                tol = 1e-6 + 1e-9 * torch.maximum(torch.ones_like(value), value.abs())
                mask &= (value - sentinel).abs() > tol
            if col == unresolved_name and sentinel_mask is not None:
                mask &= ~sentinel_mask
            if mask.any():
                nonneg_terms.append(self._rho(-value[mask] / self.robust_scale[j]))
        losses["nonnegative"] = self._mean_or_zero(nonneg_terms, ref)

        integer_terms = []
        for col in self.integer:
            j = self.index[col]
            value = raw[:, j]
            # Fractional part in float64 avoids large-angle precision loss.
            fractional = torch.remainder(value, 1.0)
            integer_terms.append(torch.sin(torch.pi * fractional).square())
        losses["integer"] = self._mean_or_zero(integer_terms, ref)

        bound_terms = []
        for col, limits in self.bounds.items():
            if col not in self.index:
                continue
            j = self.index[col]
            value = raw[:, j]
            lo, hi = map(float, limits)
            q = self.robust_scale[j]
            bound_terms.extend([self._rho((lo - value) / q), self._rho((value - hi) / q)])
        for col, spec in self.bounds_with_sentinel.items():
            if col not in self.index:
                continue
            j = self.index[col]
            value = raw[:, j]
            sent = float(spec["value"])
            lo, hi = map(float, spec["otherwise_range"])
            q = self.robust_scale[j]
            tol = 1e-6 + 1e-9 * torch.maximum(torch.ones_like(value), value.abs())
            mask = (value - sent).abs() > tol
            if mask.any():
                bound_terms.extend([self._rho((lo - value[mask]) / q),
                                    self._rho((value[mask] - hi) / q)])
        losses["bounds"] = self._mean_or_zero(bound_terms, ref)

        order_terms = []
        for low, mean, high in self.triples:
            if not all(c in self.index for c in (low, mean, high)):
                continue
            a, m, b = (raw[:, self.index[c]] for c in (low, mean, high))
            q = torch.stack([self.robust_scale[self.index[c]] for c in (low, mean, high)]).max()
            lower_mask = torch.ones_like(a, dtype=torch.bool)
            if low == unresolved_name and sentinel_mask is not None:
                lower_mask &= ~sentinel_mask
            if lower_mask.any():
                order_terms.append(self._rho((a[lower_mask] - m[lower_mask]) / q))
            # Keep unrelated constraints on the same row active, including mean <= max.
            order_terms.append(self._rho((m - b) / q))
        losses["min_mean_max"] = self._mean_or_zero(order_terms, ref)

        equality_terms = []
        for left, right in self.equalities:
            if left not in self.index or right not in self.index:
                continue
            i, j = self.index[left], self.index[right]
            q = torch.maximum(self.robust_scale[i], self.robust_scale[j])
            equality_terms.append(((raw[:, i] - raw[:, j]) / q).square())
        losses["deterministic_equalities"] = self._mean_or_zero(equality_terms, ref)

        total = ref.sum() * 0.0
        for family, loss in losses.items():
            if self.enabled[family]:
                total = total + self.weights[family] * loss
        return losses, total

    @torch.no_grad()
    def audit_violation_rates(self, standardized: torch.Tensor) -> dict[str, float]:
        """Differentiability-free family rates for training logs (including count checks)."""
        import pandas as pd
        from src.evaluation.constraint_validator import validate_frame

        raw = self.to_original(standardized).cpu().numpy()
        frame = pd.DataFrame(raw, columns=self.features)
        result = validate_frame(frame, self.features)
        records = result.records
        rows = records[records.group == "__all__"]
        out = {"invalid_row_rate": result.invalid_rate,
               "unresolved_sentinel_count": float(result.unresolved_sentinel_count)}
        mapping = {
            "nonnegative": {"nonnegative", "nonnegative_unresolved_sentinel"},
            "integer": {"integer"},
            "bounds": {"bounds", "bounds_with_sentinel"},
            "min_mean_max": {"ordered_min_mean_max"},
            "deterministic_equalities": {"deterministic_relation"},
            "count_le_packets": {"count_le_packets"},
            "nonfinite": {"nonfinite"},
        }
        for family, rule_types in mapping.items():
            subset = rows[rows.rule_type.isin(rule_types)]
            denominator = int(subset.rows.sum())
            out[f"violation_rate_{family}"] = (float(subset.violation_count.sum() / denominator)
                                                if denominator else 0.0)
        return out
