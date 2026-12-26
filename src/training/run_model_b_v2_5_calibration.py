"""Execute the B v2.5 gradient-only calibration on train-fit; writes new versioned outputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.training import calibrate_model_b_v2_weights as calibration


OUT_CSV = ROOT / "results/tables/model_b_v2_5_weight_calibration.csv"
OUT_JSON = ROOT / "results/tables/model_b_v2_5_weight_calibration_summary.json"
PREVIOUS = ROOT / "results/tables/model_b_v2_weight_calibration_v4.csv"
JOINT_ORDER = ROOT / "results/tables/model_b_v2_5_joint_order_sensitivity.csv"
JOINT_COUNTER_ORDER = ROOT / "results/tables/model_b_v2_5_joint_counter_order_sensitivity.csv"


def distribution(values):
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "q05": float(np.quantile(x, 0.05)),
        "q25": float(np.quantile(x, 0.25)),
        "q75": float(np.quantile(x, 0.75)),
        "q95": float(np.quantile(x, 0.95)),
    }


def summarize_grouped(frame, keys, metric_fields):
    result = []
    for group_key, group in frame.groupby(keys, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        item = {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v)
                for k, v in zip(keys, group_key)}
        for field in metric_fields:
            if field in group:
                item[field] = distribution(group[field])
        for flag in ("finite", "has_nan", "has_inf"):
            if flag in group:
                item[f"{flag}_count"] = int(group[flag].astype("boolean").fillna(False).sum())
        result.append(item)
    return result


def summarize_joint_order_sensitivity():
    if not JOINT_ORDER.exists():
        return {"available": False}
    frame = pd.read_csv(JOINT_ORDER)
    metrics = [
        "generator_total_loss", "combined_ratio_output", "combined_ratio_generator",
        "combined_cosine_output_to_adversarial",
        "combined_cosine_generator_to_adversarial",
    ]
    return {
        "available": True,
        "weights": summarize_grouped(frame, ["order_weight"], metrics),
        "protocol": "Same eight sample batches, model initialization, noise seeds, integer=0.1, counter=0.5, other family weights=1.0; order weight varied jointly.",
    }


def summarize_joint_counter_order_sensitivity():
    if not JOINT_COUNTER_ORDER.exists():
        return {"available": False}
    frame = pd.read_csv(JOINT_COUNTER_ORDER)
    metrics = [
        "generator_total_loss", "combined_ratio_output", "combined_ratio_generator",
        "combined_cosine_output_to_adversarial",
        "combined_cosine_generator_to_adversarial",
    ]
    return {
        "available": True,
        "weight_combinations": summarize_grouped(
            frame, ["counter_weight", "order_weight"], metrics
        ),
        "protocol": "Same eight sample batches, initialization and noise seeds; integer=0.1, nonnegative=1.0, bounds=1.0; counter and order weights jointly varied.",
    }


def compare_previous(new):
    if not PREVIOUS.exists():
        return {"available": False, "reason": "v4 calibration table not found"}
    old = pd.read_csv(PREVIOUS)
    metrics = [
        "loss_unweighted", "gradient_output_l2_unweighted",
        "gradient_generator_l2_unweighted", "ratio_output_unweighted",
        "ratio_generator_unweighted", "cosine_output_unweighted",
        "cosine_generator_unweighted", "combined_ratio_output",
        "combined_ratio_generator", "combined_cosine_output",
        "combined_cosine_generator",
    ]
    comparisons = {}
    for kind, keys in [
        ("family_probe", ["record_type", "batch", "family"]),
        ("weight_sensitivity", ["record_type", "batch", "family", "weight"]),
        ("joint_candidate_sensitivity", ["record_type", "batch", "family"]),
    ]:
        a = old[old.record_type == kind].copy()
        b = new[new.record_type == kind].copy()
        shared_keys = [k for k in keys if k in a and k in b]
        common = a.merge(b, on=shared_keys, suffixes=("_old", "_new"))
        fields = [f for f in metrics if f"{f}_old" in common and f"{f}_new" in common]
        diffs = {}
        for f in fields:
            x = pd.to_numeric(common[f"{f}_old"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(common[f"{f}_new"], errors="coerce").to_numpy(float)
            mask = np.isfinite(x) & np.isfinite(y)
            diffs[f] = float(np.max(np.abs(x[mask] - y[mask]))) if mask.any() else None
        compared = [value for value in diffs.values() if value is not None]
        comparison_tolerance = 1e-9
        comparisons[kind] = {
            "common_rows": int(len(common)),
            "max_abs_differences": diffs,
            "equivalent_within_tolerance": bool(
                compared and all(value <= comparison_tolerance for value in compared)
            ),
            "absolute_comparison_tolerance": comparison_tolerance,
            "note": "v4 had no min_mean_max weight grid; comparison covers shared rows and fields only",
        }
    return {
        "available": True,
        "previous_file": str(PREVIOUS.relative_to(ROOT)),
        "results": comparisons,
        "interpretation": "Probe gradients should be unchanged because the critic receives the same float32 copy; only real-data audit reconstruction uses float64 now.",
    }


def main():
    for path in (OUT_CSV, OUT_JSON):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite versioned output: {path}")
    result = calibration.main(OUT_CSV)
    if not OUT_CSV.exists():
        raise RuntimeError("Calibration did not create the requested new CSV.")
    if result.empty:
        raise RuntimeError("Calibration returned no records.")

    families = result[result.record_type == "family_probe"]
    sensitivity = result[result.record_type == "weight_sensitivity"]
    joint = result[result.record_type == "joint_candidate_sensitivity"]
    counters = result[result.record_type == "counter_rule_audit"]

    family_metrics = [
        "loss_unweighted", "loss_weighted",
        "gradient_output_l2_unweighted", "gradient_generator_l2_unweighted",
        "ratio_output_unweighted", "ratio_generator_unweighted",
        "cosine_output_unweighted", "cosine_generator_unweighted",
    ]
    sensitivity_metrics = [
        "loss_unweighted", "loss_weighted",
        "ratio_output_weighted", "ratio_generator_weighted",
        "combined_ratio_output", "combined_ratio_generator",
        "combined_cosine_output", "combined_cosine_generator",
    ]
    joint_metrics = [
        "joint_generator_loss", "combined_ratio_output", "combined_ratio_generator",
        "combined_cosine_output", "combined_cosine_generator",
    ] + [
        col for col in joint.columns
        if col.startswith("joint_") and any(
            token in col for token in ("_loss_weighted", "_gradient_output_l2",
                                       "_gradient_generator_l2", "_cosine_total_output",
                                       "_cosine_total_generator")
        )
    ]

    class_audits = []
    for row in families[["batch", "real_batch_hard_violations_by_class"]].drop_duplicates().itertuples(index=False):
        violations = json.loads(row.real_batch_hard_violations_by_class or "[]")
        class_audits.append({
            "batch": int(row.batch),
            "invalid_rows": int(families.loc[families.batch == row.batch, "real_batch_invalid_rows"].iloc[0]),
            "hard_violation_entries": violations,
        })

    summary = {
        "status": "gradient_probe_only_no_training",
        "protocol": {
            "sample_seed": calibration.SAMPLE_SEED,
            "model_seed": calibration.MODEL_SEED,
            "batch_seeds": calibration.SEEDS,
            "batches": calibration.N_BATCHES,
            "rows_per_batch": calibration.PER_CLASS_PER_BATCH * 12,
            "observations_per_class_per_batch": calibration.PER_CLASS_PER_BATCH,
            "classes": 12,
            "tau": calibration.TAU,
            "integer_gradient_floor": calibration.INTEGER_GRADIENT_FLOOR,
            "lambda_gp": calibration.LAMBDA_GP,
            "autograd_grad_only": True,
            "optimizer_created": False,
            "optimizer_step": False,
            "checkpoint_written": False,
            "synthetic_dataset_exported": False,
            "test_csv_read": False,
        },
        "records": int(len(result)),
        "families_by_batch": summarize_grouped(
            families, ["family"], family_metrics
        ),
        "families_per_batch": families[[
            "batch", "batch_seed", "family", *family_metrics,
            "generator_adversarial_loss", "critic_wasserstein", "critic_gradient_penalty",
            "ratio_output_weighted", "ratio_generator_weighted",
            "cosine_output_weighted", "cosine_generator_weighted",
            "finite", "has_nan", "has_inf", "real_batch_invalid_rows",
            "real_batch_rows", "real_unresolved_flow_iat_sentinel_count",
        ]].to_dict("records"),
        "adversarial_and_critic_by_batch": families[[
            "batch", "batch_seed", "generator_adversarial_loss",
            "critic_wasserstein", "critic_gradient_penalty",
        ]].drop_duplicates().to_dict("records"),
        "weight_sensitivity_by_family_and_weight": summarize_grouped(
            sensitivity, ["family", "weight"], sensitivity_metrics
        ),
        "weight_sensitivity_per_batch": sensitivity[[
            "batch", "batch_seed", "family", "weight", *sensitivity_metrics,
            "finite", "has_nan", "has_inf",
        ]].to_dict("records"),
        "joint_candidate_by_batch": joint[[
            "batch", "batch_seed", "joint_generator_loss", "combined_ratio_output",
            "combined_ratio_generator", "combined_cosine_output",
            "combined_cosine_generator", "finite", "has_nan", "has_inf",
            *[f for f in joint.columns if f.startswith("joint_") and f not in
              {"joint_generator_loss"}],
        ]].to_dict("records"),
        "joint_candidate_summary": summarize_grouped(
            joint.assign(candidate="integer=0.1;counter=0.5;others=1.0"),
            ["candidate"], joint_metrics
        ),
        "train_real_validation_by_batch_and_class": class_audits,
        "counter_rules_train_fit_audit": counters[[
            "train_fit_class", "family", "train_fit_rows",
            "counter_rule_violations", "counter_rule_violation_rate",
            "counter_scope", "status",
        ]].to_dict("records"),
        "comparison_with_previous_calibration": compare_previous(result),
        "joint_order_weight_sensitivity": summarize_joint_order_sensitivity(),
        "joint_counter_order_sensitivity": summarize_joint_counter_order_sensitivity(),
        "limits": [
            "Gradient probes use an untrained, reproducibly initialized generator and critic; they do not establish training stability or sample quality.",
            "The proposed counter relations remain audit-only candidates; calibration does not promote them to hard validator constraints.",
            "Flow IAT Min = -1 remains an unresolved sentinel.",
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "csv": str(OUT_CSV), "summary": str(OUT_JSON),
        "rows": len(result), "family_probes": len(families),
        "weight_sensitivity_probes": len(sensitivity), "joint_probes": len(joint),
        "all_family_probes_finite": bool(families.finite.all()),
        "any_nan": bool(families.has_nan.any()), "any_inf": bool(families.has_inf.any()),
        "real_validation_invalid_total": int(families[["batch", "real_batch_invalid_rows"]].drop_duplicates().real_batch_invalid_rows.sum()),
        "test_csv_read": False, "optimizer_created": False, "checkpoint_written": False,
        "synthetic_dataset_exported": False,
    }, indent=2))


if __name__ == "__main__":
    main()

