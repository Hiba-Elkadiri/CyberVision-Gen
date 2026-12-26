"""Feature-level diagnosis of the existing v3 smoke samples; reads no raw/test data."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2


def tolerance(values: np.ndarray) -> np.ndarray:
    return 1e-6 + 1e-9 * np.maximum(1.0, np.abs(values))


def main() -> None:
    source_dir = ROOT / "data/synthetic/hybrid_v3_smoke_20261219"
    out_feature = ROOT / "results/tables/hybrid_v3_smoke_feature_diagnostic.csv"
    out_class = ROOT / "results/tables/hybrid_v3_smoke_feature_by_class_diagnostic.csv"
    out_rel = ROOT / "results/tables/hybrid_v3_smoke_triplet_diagnostic.csv"
    for path in (out_feature, out_class, out_rel):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    schema = json.loads((ROOT / "configs/plausibility_constraints_v2_2_proposed.json").read_text(encoding="utf-8"))
    profile = schema["feature_profile"]
    features = profile["model_features_v2"]
    hard = schema["rules"]["hard"]
    nonnegative = set(hard["nonnegative_features"])
    integers = set(hard["integer_valued_features"])
    binary = {"SYN Flag Count", "Fwd PSH Flags", "PSH Flag Count", "URG Flag Count"}
    bounds = hard["bounds"]
    sentinel_bounds = hard["documented_sentinel_bounds"]
    fit = pd.read_csv(ROOT / "results/tables/feature_support_exact_61d.csv")
    fit = fit[fit.source.eq("train_fit")].set_index("feature")
    fit_classes = pd.read_csv(ROOT / "results/tables/feature_support_by_class_61d.csv")
    fit_classes = fit_classes[fit_classes.source.eq("train_fit")].set_index(["class", "feature"])
    feature_rows, class_rows, relation_rows, overall = [], [], [], []

    for model in ("A", "B", "C"):
        frame = pd.read_csv(source_dir / f"{model.lower()}_native.csv")
        if list(frame.columns) != features + ["Label"]:
            raise ValueError(f"Unexpected canonical feature order for {model}")
        validation = validate_frame_v2(frame, schema)
        all_values = frame[features].to_numpy(dtype=np.float64)
        for feature_index, feature in enumerate(features):
            values = all_values[:, feature_index]
            finite = np.isfinite(values)
            tol = tolerance(values)
            negative = finite & (values < -tol)
            integer_error = np.abs(values - np.rint(values))
            integer_bad = finite & (integer_error > tol) if feature in integers else np.zeros(len(frame), bool)
            binary_bad = finite & ~np.isin(values, [0.0, 1.0]) if feature in binary else np.zeros(len(frame), bool)
            nonnegative_bad = negative if feature in nonnegative else np.zeros(len(frame), bool)
            if feature == "Flow IAT Min":
                sentinel = finite & (np.abs(values + 1.0) <= tol)
                nonnegative_bad &= ~sentinel
            bound_bad = np.zeros(len(frame), dtype=bool)
            bound_severity = np.zeros(len(frame), dtype=np.float64)
            if feature in bounds:
                lo, hi = bounds[feature]
                bound_severity = np.maximum(np.maximum(lo - values, values - hi), 0.0)
                bound_bad = finite & (bound_severity > tol)
            if feature in sentinel_bounds:
                sentinel_value, (lo, hi) = sentinel_bounds[feature]["allowed_values_or_range"]
                is_sentinel = finite & (np.abs(values - float(sentinel_value)) <= tol)
                bound_severity = np.where(is_sentinel, 0.0, np.maximum(np.maximum(lo - values, values - hi), 0.0))
                bound_bad = finite & ~is_sentinel & (bound_severity > tol)
            outside_train = finite & ((values < float(fit.loc[feature, "min"])) | (values > float(fit.loc[feature, "max"])))
            real_negative_count = int(fit.loc[feature, "negative_count"])
            for label, indexes in frame.groupby("Label", sort=False).groups.items():
                idx = np.asarray(list(indexes), dtype=int)
                cls_values = values[idx]
                cls_tol = tolerance(cls_values)
                cls_neg = np.isfinite(cls_values) & (cls_values < -cls_tol)
                cls_int_err = np.abs(cls_values - np.rint(cls_values))
                cls_int_bad = np.isfinite(cls_values) & (cls_int_err > cls_tol) if feature in integers else np.zeros(len(idx), bool)
                cls_bin_bad = np.isfinite(cls_values) & ~np.isin(cls_values, [0.0, 1.0]) if feature in binary else np.zeros(len(idx), bool)
                cls_nn_bad = cls_neg if feature in nonnegative else np.zeros(len(idx), bool)
                if feature == "Flow IAT Min":
                    cls_sent = np.isfinite(cls_values) & (np.abs(cls_values + 1.0) <= cls_tol)
                    cls_nn_bad &= ~cls_sent
                cls_bound_bad = bound_bad[idx]
                cls_out = outside_train[idx]
                class_rows.append({
                    "model": model, "class": label, "feature": feature, "n": len(idx),
                    "integer_violations": int(cls_int_bad.sum()),
                    "mean_integer_distance": float(cls_int_err[np.isfinite(cls_int_err)].mean()) if np.isfinite(cls_int_err).any() else 0.0,
                    "max_integer_distance": float(cls_int_err[np.isfinite(cls_int_err)].max()) if np.isfinite(cls_int_err).any() else 0.0,
                    "negative_values": int(cls_neg.sum()), "most_negative": float(np.min(cls_values[np.isfinite(cls_values)])) if np.isfinite(cls_values).any() else np.nan,
                    "hard_nonnegative_violations": int(cls_nn_bad.sum()),
                    "binary_violations": int(cls_bin_bad.sum()),
                    "bounds_violations": int(cls_bound_bad.sum()),
                    "outside_train_minmax": int(cls_out.sum()),
                })
            val_records = validation.records
            for rule in ("nonfinite", "nonnegative", "nonnegative_unresolved_sentinel", "integer", "bounds", "bounds_with_sentinel"):
                rec = val_records[(val_records.group == "__all__") & (val_records.rule_type == rule)
                                  & (val_records.variable_or_relation == feature)]
                if not rec.empty:
                    count = int(rec.iloc[0].violation_count)
                    if rule == "nonnegative": nonnegative_bad_count = count
                    elif rule == "nonnegative_unresolved_sentinel": nonnegative_bad_count = count
                    elif rule == "integer": integer_bad_count = count
                    elif rule in ("bounds", "bounds_with_sentinel"): bound_bad_count = count
            feature_rows.append({
                "model": model, "feature": feature, "n": len(values),
                "train_fit_negative_count": real_negative_count,
                "integer_required": feature in integers,
                "integer_violations": int(integer_bad.sum()),
                "integer_violation_rate": float(integer_bad.mean()) if feature in integers else 0.0,
                "mean_distance_to_nearest_integer": float(integer_error[finite].mean()) if finite.any() else np.nan,
                "max_distance_to_nearest_integer": float(integer_error[finite].max()) if finite.any() else np.nan,
                "negative_generated": int(negative.sum()), "most_negative_generated": float(np.min(values[finite])) if finite.any() else np.nan,
                "hard_nonnegative_applicable": feature in nonnegative,
                "hard_nonnegative_violations": int(nonnegative_bad.sum()),
                "binary_required": feature in binary, "binary_violations": int(binary_bad.sum()),
                "bounds_violations": int(bound_bad.sum()), "max_bound_excess": float(bound_severity.max()),
                "outside_train_minmax": int(outside_train.sum()),
            })

        triples = list(hard["ordered_min_mean_max"])
        triples.append(schema["rules"]["conditional"]["Flow_IAT_min_mean_max"]["triple"])
        for low, mean, high in triples:
            lo = frame[low].to_numpy(np.float64); mid = frame[mean].to_numpy(np.float64); hi = frame[high].to_numpy(np.float64)
            tol = 1e-6 + 1e-9 * np.maximum.reduce([np.ones(len(lo)), np.abs(lo), np.abs(mid), np.abs(hi)])
            low_bad = lo > mid + tol
            if low == "Flow IAT Min": low_bad &= np.abs(lo + 1.0) > tol
            high_bad = mid > hi + tol
            severity = np.maximum(np.maximum(lo - mid, mid - hi), 0.0)
            for label, idx in frame.groupby("Label", sort=False).groups.items():
                idx = np.asarray(list(idx), dtype=int)
                relation_rows.append({"model": model, "class": label, "triplet": f"{low} <= {mean} <= {high}",
                                      "n": len(idx), "lower_order_violations": int(low_bad[idx].sum()),
                                      "upper_order_violations": int(high_bad[idx].sum()),
                                      "max_order_excess": float(severity[idx].max())})
        overall.append({"model": model, "rows": len(frame), "invalid_rows": validation.invalid_rows,
                        "invalid_rate": validation.invalid_rate,
                        "nonfinite_values": int((~np.isfinite(all_values)).sum()),
                        "strict_binary_violations": int(sum(row["binary_violations"] for row in feature_rows if row["model"] == model)),
                        "train_fit_negative_features_with_rule_conflict": [
                            f for f in features if f in nonnegative and int(fit.loc[f, "negative_count"]) > 0
                        ]})

    pd.DataFrame(feature_rows).to_csv(out_feature, index=False)
    pd.DataFrame(class_rows).to_csv(out_class, index=False)
    pd.DataFrame(relation_rows).to_csv(out_rel, index=False)
    (ROOT / "results/tables/hybrid_v3_smoke_invalidity_diagnostic_summary.json").write_text(
        json.dumps({"models": overall, "train_only_sources": ["already generated v3 native samples", "existing train_fit descriptive tables"],
                    "train_monitor_used_for_fit": False, "test_csv_read": False}, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(overall, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

