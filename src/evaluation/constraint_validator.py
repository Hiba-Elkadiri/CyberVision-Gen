"""Dataset-grounded CIC-IDS2017 plausibility validation in original units."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


ABS_TOL = 1e-6
REL_TOL = 1e-9

# These are count/size/time features in the selected CICFlowMeter schema.
# Means, standard deviations and rates are intentionally not marked integral.
INTEGER_FEATURES = {
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Fwd IAT Total", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total",
    "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Fwd Header Length",
    "Fwd Header Length.1", "Bwd Header Length", "Min Packet Length",
    "Max Packet Length", "SYN Flag Count", "PSH Flag Count", "URG Flag Count",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Down/Up Ratio",
}

# CICFlowMeter defines these as occurrence counts, not Boolean flags.
BINARY_FEATURES: set[str] = set()

INIT_WINDOW_SENTINELS = {"Init_Win_bytes_forward": -1.0,
                         "Init_Win_bytes_backward": -1.0}
UNRESOLVED_SENTINELS = {"Flow IAT Min": -1.0}

MIN_MEAN_MAX = [
    ("Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max"),
    ("Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max"),
    ("Min Packet Length", "Packet Length Mean", "Max Packet Length"),
    ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"),
    ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max"),
    ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max"),
    ("Active Min", "Active Mean", "Active Max"),
    ("Idle Min", "Idle Mean", "Idle Max"),
]

# Checked across all 1,765,599 prepared train rows (raw-unit equivalent).
DETERMINISTIC_RELATIONS = [
    ("Fwd Header Length.1", "Fwd Header Length"),
    ("Avg Fwd Segment Size", "Fwd Packet Length Mean"),
    ("Subflow Fwd Packets", "Total Fwd Packets"),
    ("Subflow Bwd Packets", "Total Backward Packets"),
    ("Avg Bwd Segment Size", "Bwd Packet Length Mean"),
]

# These relations are monitored for distributional diagnostics only. CICFlowMeter
# describes subflow byte fields as averages; they are not universal equalities.
EMPIRICAL_RELATIONS = [
    ("Subflow Fwd Bytes", "Total Length of Fwd Packets"),
    ("Subflow Bwd Bytes", "Total Length of Bwd Packets"),
]


def _tol(*arrays: np.ndarray) -> np.ndarray:
    scale = np.ones_like(np.asarray(arrays[0], dtype=np.float64))
    for array in arrays:
        scale = np.maximum(scale, np.abs(np.asarray(array, dtype=np.float64)))
    return ABS_TOL + REL_TOL * scale


@dataclass
class ValidationResult:
    rows: int
    invalid_rows: int
    invalid_rate: float
    unresolved_sentinel_count: int
    records: pd.DataFrame
    row_invalid: np.ndarray


def validate_frame(frame: pd.DataFrame, features: list[str], label_col: str = "Label") -> ValidationResult:
    """Return per-rule/per-class violation counts and invalid-row mask.

    Input features must be in original CICFlowMeter units. Sentinels under
    investigation are reported separately and are not silently called valid or
    invalid. Binary rules are empty because no selected field is Boolean by
    definition; PSH/URG fields are count variables.
    """
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes pour validation : {missing}")
    n = len(frame)
    labels = (frame[label_col].astype("string").fillna("<MISSING_LABEL>").astype(str).to_numpy()
              if label_col in frame else np.full(n, "<NO_LABEL>", dtype=object))
    groups = [("__all__", np.ones(n, dtype=bool))]
    groups += [(str(label), labels == label) for label in sorted(set(labels))]
    row_invalid = np.zeros(n, dtype=bool)
    records: list[dict] = []

    def record(rule_type: str, variable: str, bad: np.ndarray,
               *, unresolved: np.ndarray | None = None, hard: bool = True):
        bad = np.asarray(bad, dtype=bool)
        if hard:
            row_invalid[:] |= bad
        for group, mask in groups:
            denominator = int(mask.sum())
            invalid = int((bad & mask).sum())
            unresolved_count = int((unresolved & mask).sum()) if unresolved is not None else 0
            records.append({
                "group": group,
                "rule_type": rule_type,
                "variable_or_relation": variable,
                "hard_constraint": hard,
                "rows": denominator,
                "violation_count": invalid,
                "violation_rate": invalid / denominator if denominator else 0.0,
                "unresolved_sentinel_count": unresolved_count,
            })

    values: dict[str, np.ndarray] = {}
    finite_masks: dict[str, np.ndarray] = {}
    for col in features:
        x = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
        values[col] = x
        finite = np.isfinite(x)
        finite_masks[col] = finite
        record("nonfinite", col, ~finite)

    sentinel_masks: dict[str, np.ndarray] = {}
    for col, sentinel in {**INIT_WINDOW_SENTINELS, **UNRESOLVED_SENTINELS}.items():
        if col not in values:
            continue
        x = values[col]
        mask = finite_masks[col] & (np.abs(x - sentinel) <= _tol(x))
        sentinel_masks[col] = mask
        record("sentinel_observed" if col in UNRESOLVED_SENTINELS else "sentinel_allowed",
               f"{col}={sentinel:g}", np.zeros(n, dtype=bool), unresolved=mask, hard=False)

    # Dataset-backed non-negative flow statistics. Init-window and unresolved
    # Flow IAT Min sentinels are handled explicitly above.
    nonnegative = [c for c in features
                   if c not in INIT_WINDOW_SENTINELS and c not in UNRESOLVED_SENTINELS]
    for col in nonnegative:
        x = values[col]
        bad = finite_masks[col] & (x < -_tol(x))
        record("nonnegative", col, bad)
    if "Flow IAT Min" in values:
        x = values["Flow IAT Min"]
        sentinel = sentinel_masks.get("Flow IAT Min", np.zeros(n, dtype=bool))
        bad = finite_masks["Flow IAT Min"] & ~sentinel & (x < -_tol(x))
        record("nonnegative_unresolved_sentinel", "Flow IAT Min", bad)

    integer_columns = sorted(INTEGER_FEATURES.intersection(features))
    for col in integer_columns:
        x = values[col]
        skip = sentinel_masks.get(col, np.zeros(n, dtype=bool))
        bad = finite_masks[col] & ~skip & (np.abs(x - np.rint(x)) > _tol(x))
        record("integer", col, bad)

    for col in BINARY_FEATURES.intersection(features):
        x = values[col]
        bad = finite_masks[col] & (np.minimum(np.abs(x), np.abs(x - 1.0)) > _tol(x))
        record("binary", col, bad)

    if "Destination Port" in values:
        x = values["Destination Port"]
        t = _tol(x)
        bad = finite_masks["Destination Port"] & ((x < -t) | (x > 65535.0 + t))
        record("bounds", "Destination Port [0,65535]", bad)

    for col, sentinel in INIT_WINDOW_SENTINELS.items():
        if col not in values:
            continue
        x = values[col]
        is_sentinel = sentinel_masks[col]
        t = _tol(x)
        bad = finite_masks[col] & ~is_sentinel & ((x < -t) | (x > 65535.0 + t))
        record("bounds_with_sentinel", f"{col} in -1 or [0,65535]", bad)

    # Per-direction flag occurrence counts cannot exceed packet counts.
    count_relations = [
        ("Fwd PSH Flags", "Total Fwd Packets"),
        ("Bwd PSH Flags", "Total Backward Packets"),
        ("Fwd URG Flags", "Total Fwd Packets"),
        ("Bwd URG Flags", "Total Backward Packets"),
        ("SYN Flag Count", "Total Fwd Packets + Total Backward Packets"),
        ("PSH Flag Count", "Total Fwd Packets + Total Backward Packets"),
        ("URG Flag Count", "Total Fwd Packets + Total Backward Packets"),
    ]
    for count_col, packet_expr in count_relations:
        if count_col not in values:
            continue
        needed = (["Total Fwd Packets", "Total Backward Packets"]
                  if "+" in packet_expr else [packet_expr])
        if any(c not in values for c in needed):
            continue
        upper = sum((values[c] for c in needed), np.zeros(n, dtype=np.float64))
        x = values[count_col]
        t = _tol(x, upper)
        finite = finite_masks[count_col] & np.logical_and.reduce([finite_masks[c] for c in needed])
        bad = finite & ((x < -_tol(x)) | (x > upper + t))
        record("count_le_packets", f"{count_col} <= {packet_expr}", bad)

    for low, mean, high in MIN_MEAN_MAX:
        if not all(c in values for c in (low, mean, high)):
            continue
        x0, xm, x1 = values[low], values[mean], values[high]
        finite = finite_masks[low] & finite_masks[mean] & finite_masks[high]
        unresolved = np.zeros(n, dtype=bool)
        if low == "Flow IAT Min":
            unresolved = sentinel_masks.get(low, unresolved)
            finite &= ~unresolved
        t = _tol(x0, xm, x1)
        bad = finite & ((x0 > xm + t) | (xm > x1 + t))
        record("ordered_min_mean_max", f"{low} <= {mean} <= {high}", bad)

    for left, right in DETERMINISTIC_RELATIONS:
        if left not in values or right not in values:
            continue
        x, y = values[left], values[right]
        finite = finite_masks[left] & finite_masks[right]
        bad = finite & (np.abs(x - y) > _tol(x, y))
        record("deterministic_relation", f"{left} = {right}", bad)

    for left, right in EMPIRICAL_RELATIONS:
        if left not in values or right not in values:
            continue
        x, y = values[left], values[right]
        finite = finite_masks[left] & finite_masks[right]
        close = finite & (np.abs(x - y) <= _tol(x, y))
        record("empirical_relation_monitor", f"{left} ≈ {right}",
               np.zeros(n, dtype=bool), unresolved=finite & ~close, hard=False)

    return ValidationResult(n, int(row_invalid.sum()),
                            float(row_invalid.mean()) if n else 0.0,
                            int(sum(sentinel_masks.get(col, np.zeros(n, dtype=bool)).sum()
                                    for col in UNRESOLVED_SENTINELS)),
                            pd.DataFrame(records), row_invalid)
