"""Read-only numeric-path regression for B v2. Never reads test.csv or generates data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.training.calibrate_model_b_v2_weights import (
    read_fit_sample_and_audit,
    inverse_train_fit_values,
)
from src.evaluation.test_constraint_validator_v2_regression import (
    FEATURES, SCHEMA, valid_native_row,
)


PARAMS = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
OUTPUT = ROOT / "results/tables/model_b_v2_4_precision_regression_tests.csv"


def validate(values, labels):
    frame = pd.DataFrame(values, columns=FEATURES)
    frame["Label"] = labels
    return validate_frame_v2(frame, SCHEMA)


def record(rows, test_name, sample, batch="", expected="", detail=""):
    rows.append({
        "test": test_name,
        "batch": batch,
        "rows": sample.rows,
        "invalid_rows": sample.invalid_rows,
        "invalid_rate": sample.invalid_rate,
        "expected": expected,
        "passed": sample.invalid_rows == 0 if expected == "0 invalid" else None,
        "detail": detail,
    })


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    batches, classes, *_ = read_fit_sample_and_audit(FEATURES, PARAMS, SCHEMA)
    mean = np.asarray([PARAMS["scaler_mean"][f] for f in FEATURES], dtype=np.float64)
    scale = np.asarray([PARAMS["scaler_scale"][f] for f in FEATURES], dtype=np.float64)
    results = []

    # A: exact calibration sample, kept float64 through inverse and strict validation.
    all_z, all_labels = [], []
    for i, (z64, labels) in enumerate(batches, start=1):
        if z64.dtype != np.float64:
            raise TypeError(f"batch {i} audit dtype must remain float64; got {z64.dtype}")
        raw64 = inverse_train_fit_values(z64, FEATURES, PARAMS)
        v64 = validate(raw64, labels)
        record(results, "A_train_fit_float64_inverse", v64, i,
               "0 invalid", "reconstructed calibration batch; unrounded float64 path")
        all_z.append(z64)
        all_labels.extend(labels)
    z960 = np.concatenate(all_z, axis=0)
    raw960 = inverse_train_fit_values(z960, FEATURES, PARAMS)
    v960 = validate(raw960, all_labels)
    record(results, "A_train_fit_float64_inverse", v960, "all", "0 invalid",
           "same deterministic 960-row calibration sample")

    # D: intentionally reproduce the old lossy path for comparison only.
    old_z32 = z960.astype(np.float32)
    old_inverse = old_z32.astype(np.float64) * scale + mean
    vold = validate(old_inverse, all_labels)
    record(results, "D_legacy_float32_then_inverse", vold, "all", "960 invalid",
           "negative control; conversion after float32 does not restore precision")
    results[-1]["passed"] = vold.invalid_rows == 960
    for i, (z64, labels) in enumerate(batches, start=1):
        z32 = z64.astype(np.float32)
        old = z32.astype(np.float64) * scale + mean
        v = validate(old, labels)
        record(results, "D_legacy_float32_then_inverse", v, i, "120 invalid",
               "negative control, same observations")
        results[-1]["passed"] = v.invalid_rows == 120

    # Explicit dtype guard regression.
    rejected = False
    try:
        inverse_train_fit_values(old_z32, FEATURES, PARAMS)
    except TypeError:
        rejected = True
    results.append({"test": "dtype_guard_rejects_float32", "batch": "all",
                    "rows": len(old_z32), "invalid_rows": "", "invalid_rate": "",
                    "expected": "TypeError", "passed": rejected,
                    "detail": "guard runs before inverse scaler"})

    # B: same historical monitor protocol: first ten rows per class, float64 inverse.
    mon_path = ROOT / "data/processed/model_b_v2/train_monitor.csv"
    monitor = pd.read_csv(mon_path)
    sample = pd.concat([g.head(10) for _, g in monitor.groupby("Label", sort=True)],
                       ignore_index=True)
    zm = sample[FEATURES].to_numpy(dtype=np.float64)
    ym = sample["Label"].astype(str).tolist()
    vm = validate(inverse_train_fit_values(zm, FEATURES, PARAMS), ym)
    record(results, "B_monitor_float64_inverse", vm, "all", "0 invalid",
           "first 10 rows per class, same previous audit protocol")

    # C: validator fixtures, including a materially non-integral negative case.
    fixtures = [
        ("fixture_positive_valid_native", valid_native_row(), "0 invalid"),
        ("fixture_negative_noninteger_1_25", {**valid_native_row(), "Total Fwd Packets": 1.25}, "1 invalid"),
        ("fixture_negative_port_out_of_bounds", {**valid_native_row(), "Destination Port": 65536.0}, "1 invalid"),
        ("fixture_negative_idle_order", {**valid_native_row(), "Idle Min": 2.0, "Idle Mean": 1.0, "Idle Max": 3.0}, "1 invalid"),
        ("fixture_positive_unresolved_flow_iat_sentinel", {**valid_native_row(), "Flow IAT Min": -1.0}, "0 invalid"),
    ]
    for name, row, expected in fixtures:
        v = validate(np.asarray([[row[f] for f in FEATURES]], dtype=np.float64), [row["Label"]])
        passed = (v.invalid_rows == int(expected.split()[0]))
        detail = "Flow IAT Min sentinel unresolved count=" + str(v.unresolved_sentinel_count) if "sentinel" in name else ""
        results.append({"test": name, "batch": "fixture", "rows": 1,
                        "invalid_rows": v.invalid_rows, "invalid_rate": v.invalid_rate,
                        "expected": expected, "passed": passed, "detail": detail})
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT, index=False, float_format="%.12g", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT), "rows_960": v960.rows, "invalid_960": v960.invalid_rows,
        "monitor_rows": vm.rows, "monitor_invalid": vm.invalid_rows,
        "legacy_float32_rows": vold.rows, "legacy_float32_invalid": vold.invalid_rows,
        "dtype_guard_rejected_float32": rejected, "fixture_results": len(fixtures),
        "all_passed": bool(df["passed"].fillna(False).all()),
        "test_csv_read": False, "optimizer_created": False, "synthetic_dataset_generated": False,
    }, indent=2))


if __name__ == "__main__":
    main()

