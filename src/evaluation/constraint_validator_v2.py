"""Independent schema-driven validator for the B v2 61-feature profile."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ValidationResultV2:
    rows: int
    invalid_rows: int
    invalid_rate: float
    unresolved_sentinel_count: int
    records: pd.DataFrame
    row_invalid: np.ndarray


def _tol(*arrays: np.ndarray) -> np.ndarray:
    scale = np.ones_like(np.asarray(arrays[0], dtype=np.float64))
    for a in arrays:
        scale = np.maximum(scale, np.abs(np.asarray(a, dtype=np.float64)))
    return 1e-6 + 1e-9 * scale


def validate_frame_v2(frame: pd.DataFrame, schema: dict,
                      label_col: str = "Label") -> ValidationResultV2:
    features = schema["feature_profile"]["model_features_v2"]
    if len(features) != 61 or len(set(features)) != 61:
        raise ValueError("B v2 schema must contain 61 unique model features.")
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise ValueError(f"Missing B v2 features: {missing}")
    n = len(frame)
    labels = (frame[label_col].astype("string").fillna("<MISSING_LABEL>").astype(str).to_numpy()
              if label_col in frame else np.full(n, "<NO_LABEL>", dtype=object))
    groups = [("__all__", np.ones(n, dtype=bool))]
    groups.extend((str(c), labels == c) for c in sorted(set(labels)))
    invalid = np.zeros(n, dtype=bool)
    records: list[dict[str, Any]] = []
    x = {f: pd.to_numeric(frame[f], errors="coerce").to_numpy(dtype=np.float64)
         for f in features}
    finite = {f: np.isfinite(x[f]) for f in features}

    def record(rule: str, variable: str, bad: np.ndarray, hard: bool = True,
               unresolved: np.ndarray | None = None):
        bad = np.asarray(bad, dtype=bool)
        if hard:
            invalid[:] |= bad
        for group, mask in groups:
            records.append({
                "group": group, "rule_type": rule, "variable_or_relation": variable,
                "hard_constraint": hard, "rows": int(mask.sum()),
                "violation_count": int((bad & mask).sum()),
                "violation_rate": float((bad & mask).sum() / mask.sum()) if mask.any() else 0.0,
                "unresolved_sentinel_count": int((unresolved & mask).sum()) if unresolved is not None else 0,
            })

    hard = schema["rules"]["hard"]
    for f in features:
        record("nonfinite", f, ~finite[f])
    for f in hard["nonnegative_features"]:
        record("nonnegative", f, finite[f] & (x[f] < -_tol(x[f])))
    sent = schema["rules"]["conditional"]["Flow_IAT_Min_unresolved_sentinel"]
    sf = sent["feature"]
    sv = float(sent["value"])
    flow_mask = finite[sf] & (np.abs(x[sf] - sv) <= _tol(x[sf]))
    record("sentinel_unresolved", f"{sf}={sv:g}", np.zeros(n, dtype=bool),
           hard=False, unresolved=flow_mask)
    record("nonnegative_unresolved_sentinel", sf,
           finite[sf] & ~flow_mask & (x[sf] < -_tol(x[sf])))
    init_sent = schema["rules"]["conditional"]["init_window_sentinels"]
    init_mask: dict[str, np.ndarray] = {}
    for f in init_sent["features"]:
        init_mask[f] = finite[f] & (np.abs(x[f] - float(init_sent["value"])) <= _tol(x[f]))
        record("sentinel_allowed", f"{f}=-1", np.zeros(n, dtype=bool),
               hard=False, unresolved=init_mask[f])

    integer = hard["integer_valued_features"]
    for f in integer:
        skip = flow_mask if f == sf else np.zeros(n, dtype=bool)
        bad = finite[f] & ~skip & (np.abs(x[f] - np.rint(x[f])) > _tol(x[f]))
        record("integer", f, bad)

    for f, bounds in hard["bounds"].items():
        lo, hi = map(float, bounds)
        record("bounds", f, finite[f] & ((x[f] < lo - _tol(x[f])) | (x[f] > hi + _tol(x[f]))))
    for f, spec in hard["documented_sentinel_bounds"].items():
        sentinel_value = float(spec["allowed_values_or_range"][0])
        lo, hi = map(float, spec["allowed_values_or_range"][1])
        tol = _tol(x[f])
        bad = finite[f] & ~init_mask[f] & ((x[f] < lo - tol) | (x[f] > hi + tol))
        record("bounds_with_sentinel", f, bad)

    triples = list(hard["ordered_min_mean_max"])
    triples.append(sent["triple"] if "triple" in sent else
                   schema["rules"]["conditional"]["Flow_IAT_min_mean_max"]["triple"])
    for low, mean, high in triples:
        ok = finite[low] & finite[mean] & finite[high]
        lower_bad = x[low] > x[mean] + _tol(x[low], x[mean])
        upper_bad = x[mean] > x[high] + _tol(x[mean], x[high])
        if low == sf:
            lower_bad &= ~flow_mask
        bad = ok & (lower_bad | upper_bad)
        record("ordered_min_mean_max", f"{low} <= {mean} <= {high}", bad)

    # Preserve earlier schemas that explicitly declared these as hard rules.
    for item in hard.get("event_count_upper_bounds", []):
        count = item["count"]
        upper_fields = [p.strip() for p in item["upper"].split("+")]
        upper = np.zeros(n, dtype=np.float64)
        good = finite[count].copy()
        for f in upper_fields:
            upper += x[f]
            good &= finite[f]
        tol = _tol(x[count], upper)
        bad = good & ((x[count] < -_tol(x[count])) | (x[count] > upper + tol))
        record("event_count_upper_bound", f"{count} <= {item['upper']}", bad)

    # In schema v2.2, candidate event-count relations are audit-only and must
    # never contribute to the hard invalid-row mask.
    audit_rules = schema["rules"].get("audit_only", {}).get(
        "event_count_upper_bounds", [])
    for item in audit_rules:
        count = item["count"]
        upper_fields = [p.strip() for p in item["upper"].split("+")]
        upper = np.zeros(n, dtype=np.float64)
        good = finite[count].copy()
        for f in upper_fields:
            upper += x[f]
            good &= finite[f]
        tol = _tol(x[count], upper)
        bad = good & ((x[count] < -_tol(x[count])) | (x[count] > upper + tol))
        record("audit_event_count_upper_bound", f"{count} <= {item['upper']}",
               bad, hard=False, unresolved=bad)

    # Monitors are intentionally non-hard and never mark a row invalid.
    for monitor in schema["rules"].get("empirical_monitors_only", []):
        relation = monitor["relation"]
        left, right = [v.strip() for v in relation.split("==")]
        good = finite[left] & finite[right]
        diff = np.abs(x[left] - x[right])
        record("empirical_relation_monitor", relation,
               good & (diff > _tol(x[left], x[right])), hard=False,
               unresolved=good & (diff > _tol(x[left], x[right])))

    return ValidationResultV2(n, int(invalid.sum()), float(invalid.mean()) if n else 0.0,
                              int(flow_mask.sum()), pd.DataFrame(records), invalid)
