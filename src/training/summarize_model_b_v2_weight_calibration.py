"""Summarize the versioned B v2 weight calibration CSV into JSON for reporting."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results/tables/model_b_v2_weight_calibration.csv"
OUT = ROOT / "results/tables/model_b_v2_weight_calibration_summary_final.json"
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def stats(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "count": int(len(values)),
        "mean": float(values.mean()) if len(values) else None,
        "std_sample": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "median": float(values.median()) if len(values) else None,
        **{f"q{int(q * 100)}": float(values.quantile(q)) if len(values) else None
           for q in QUANTILES},
    }


def main() -> dict:
    data = pd.read_csv(CSV, low_memory=False)
    family = data[data.record_type == "family_probe"]
    sensitivity = data[data.record_type == "weight_sensitivity"]
    audit = data[data.record_type == "counter_rule_audit"]
    joint = data[data.record_type == "joint_candidate_sensitivity"]
    real_probe = family[family.family == "nonnegative"]
    violation_counts = Counter()
    for serialized in real_probe["real_batch_hard_violation_rules"].fillna("[]"):
        for item in json.loads(serialized):
            violation_counts[f'{item["rule_type"]}: {item["variable_or_relation"]}'] += int(item["violation_count"])
    family_metrics = [
        "loss_unweighted", "gradient_output_l2_unweighted", "gradient_generator_l2_unweighted",
        "ratio_output_unweighted", "ratio_generator_unweighted",
        "cosine_output_unweighted", "cosine_generator_unweighted",
    ]
    sensitivity_metrics = [
        "loss_weighted", "ratio_output_weighted", "ratio_generator_weighted",
        "cosine_output_weighted", "cosine_generator_weighted",
        "combined_ratio_generator", "combined_cosine_generator",
    ]
    result = {
        "status": "summary_only_no_training",
        "protocol": {"batches": 8, "batch_size": 120, "per_class_per_batch": 10,
                     "unique_real_train_fit_rows": 960, "model_seed": 7001,
                     "batch_seeds": [20261211 + i * 101 for i in range(8)],
                     "optimizer_created": False, "optimizer_step": False,
                     "test_read": False},
        "family_probe_statistics": {
            str(name): {metric: stats(group[metric]) for metric in family_metrics}
            for name, group in family.groupby("family", sort=True)
        },
        "weight_sensitivity_statistics": {
            f"{family_name}|{float(weight):g}": {
                metric: stats(group[metric]) for metric in sensitivity_metrics
            }
            for (family_name, weight), group in sensitivity.groupby(["family", "weight"], sort=True)
        },
        "counter_rule_audit": audit.fillna("").to_dict("records"),
        "joint_candidate_statistics": {
            metric: stats(joint[metric]) for metric in [
                "joint_generator_loss", "combined_ratio_output", "combined_ratio_generator",
                "combined_cosine_output", "combined_cosine_generator",
                "integer_loss_weighted", "integer_ratio_generator_weighted",
                "event_count_loss_weighted", "event_count_ratio_generator_weighted",
            ]
        },
        "batch_stability": {
            "all_finite": bool(family["finite"].astype(bool).all()),
            "total_invalid_rows_across_real_batches": int(family["real_batch_invalid_rows"].sum()),
            "total_rows_across_real_batches": int(family["real_batch_rows"].sum()),
            "counter_violations_across_real_batches": int(family["real_counter_rule_violations"].sum()),
            "sampled_real_hard_violations_by_rule_across_8_batches": dict(violation_counts),
            "native_debug_by_batch": {
                str(int(row.batch)): json.loads(row.real_native_debug)
                for row in real_probe[["batch", "real_native_debug"]].itertuples(index=False)
            },
        },
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUT), "family_count": len(result["family_probe_statistics"]),
        "sensitivity_cases": len(result["weight_sensitivity_statistics"]),
        "counter_audit_rows": len(audit), "all_finite": result["batch_stability"]["all_finite"],
    }, indent=2))
    return result


if __name__ == "__main__":
    main()
