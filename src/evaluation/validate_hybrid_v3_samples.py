"""Train-only validation and duplicate scan for E1/E2 smoke samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.training.train_hybrid_v3 import available_ram_gib


def exact_training_duplicate_scan(
    fit_path: Path,
    generated: pd.DataFrame,
    features: list[str],
    means: np.ndarray,
    scales: np.ndarray,
    *,
    chunksize: int = 5000,
) -> dict[int, bool]:
    """Hash-filter candidates, then compare full float64 rows exactly."""
    gen_values = generated[features].to_numpy(dtype=np.float64)
    gen_hash = pd.util.hash_pandas_object(pd.DataFrame(gen_values, columns=features), index=False).to_numpy()
    lookup: dict[int, list[int]] = {}
    for i, value in enumerate(gen_hash):
        lookup.setdefault(int(value), []).append(i)
    found: set[int] = set()
    usecols = [*features]
    for chunk_no, chunk in enumerate(
        pd.read_csv(fit_path, usecols=usecols, chunksize=chunksize, low_memory=False), start=1
    ):
        if chunk_no % 50 == 0 and available_ram_gib() < 0.9:
            raise MemoryError("RAM safety stop during train_fit duplicate scan")
        native = chunk.to_numpy(dtype=np.float64, copy=False) * scales + means
        hashes = pd.util.hash_pandas_object(pd.DataFrame(native, columns=features), index=False).to_numpy()
        for row_index in np.flatnonzero(np.isin(hashes, np.fromiter(lookup.keys(), dtype=np.uint64))):
            for gen_index in lookup.get(int(hashes[row_index]), ()):
                if np.array_equal(native[row_index], gen_values[gen_index]):
                    found.add(gen_index)
        if len(found) == len(gen_values):
            break
    return {i: i in found for i in range(len(gen_values))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic/hybrid_v3_smoke_20261219"))
    parser.add_argument("--chunksize", type=int, default=5000)
    parser.add_argument("--tag", default="hybrid_v3_smoke")
    args = parser.parse_args()
    synthetic_dir = args.synthetic_dir if args.synthetic_dir.is_absolute() else ROOT / args.synthetic_dir
    if args.chunksize <= 0:
        raise ValueError("chunksize must be positive")
    config = json.loads((synthetic_dir / "metadata.json").read_text(encoding="utf-8"))
    params = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "configs/plausibility_constraints_v2_2_proposed.json").read_text(encoding="utf-8"))
    features = list(params["features"])
    means = np.asarray([params["scaler_mean"][name] for name in features], dtype=np.float64)
    scales = np.asarray([params["scaler_scale"][name] for name in features], dtype=np.float64)
    class_audit = pd.read_csv(ROOT / "results/tables/feature_support_by_class_61d.csv")
    monitor_audit = class_audit[class_audit.source.eq("train_monitor")].set_index(["class", "feature"])
    fit_audit = pd.read_csv(ROOT / "results/tables/feature_support_exact_61d.csv")
    fit_audit = fit_audit[fit_audit.source.eq("train_fit")].set_index("feature")
    result_dir = ROOT / "results/tables"
    outputs = [
        result_dir / f"{args.tag}_validation_summary.json",
        result_dir / f"{args.tag}_violations_by_class.csv",
        result_dir / f"{args.tag}_binary_by_class.csv",
        result_dir / f"{args.tag}_distribution_by_class.csv",
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite validation artefacts: {existing}")
    summaries, rules, distributions, binary_rows = [], [], [], []

    for model_name in ("A", "B", "C"):
        path = synthetic_dir / f"{model_name.lower()}_native.csv"
        frame = pd.read_csv(path)
        if list(frame.columns) != features + ["Label"]:
            raise ValueError(f"Unexpected feature order in {path.name}")
        native = frame[features].to_numpy(dtype=np.float64)
        result = validate_frame_v2(frame, schema)
        invalid_by_class = {}
        for label in frame.Label.astype(str).unique():
            mask = frame.Label.astype(str).to_numpy() == label
            invalid_by_class[label] = int(result.row_invalid[mask].sum())
        strict_binary_counts = {}
        for feature in ["SYN Flag Count", "Fwd PSH Flags", "PSH Flag Count", "URG Flag Count"]:
            for label, group in frame.groupby("Label", sort=False):
                values = pd.to_numeric(group[feature], errors="coerce").to_numpy(dtype=np.float64)
                violations = int((~np.isfinite(values) | ~np.isin(values, [0.0, 1.0])).sum())
                binary_rows.append({"model": model_name, "class": label, "feature": feature,
                                    "rows": len(group), "binary_violations": violations})
                strict_binary_counts[f"{label}|{feature}"] = violations
        row_hash_duplicates = int(frame.duplicated(subset=features, keep=False).sum())
        cross_train = exact_training_duplicate_scan(
            ROOT / "data/processed/model_b_v2/train_fit.csv", frame, features, means, scales,
            chunksize=args.chunksize,
        )
        for _, row in result.records[result.records.group.ne("__all__") & result.records.hard_constraint].iterrows():
            rules.append({"model": model_name, "class": row.group, "rule_type": row.rule_type,
                          "rule": row.variable_or_relation, "rows": row.rows,
                          "violations": row.violation_count, "violation_rate": row.violation_rate})
        for label, group in frame.groupby("Label", sort=False):
            real = monitor_audit.loc[(label, slice(None)), :]
            real = real.reset_index().set_index("feature")
            for feature in features:
                values = group[feature].to_numpy(dtype=np.float64)
                ref = real.loc[feature]
                fit_ref = fit_audit.loc[feature]
                low, high = float(fit_ref["min"]), float(fit_ref["max"])
                distributions.append({
                    "model": model_name, "class": label, "feature": feature, "generated_n": len(values),
                    "generated_mean": float(np.mean(values)), "generated_median": float(np.median(values)),
                    "generated_min": float(np.min(values)), "generated_max": float(np.max(values)),
                    "monitor_mean_descriptive": float(ref["mean"]),
                    "monitor_median_descriptive": float(ref["median"]),
                    "monitor_std_descriptive": float(ref["std"]),
                    "outside_fit_minmax_count": int(((values < low) | (values > high)).sum()),
                    "outside_fit_minmax_is_hard_violation": False,
                })
        summaries.append({
            "model": model_name, "rows": len(frame), "classes": int(frame.Label.nunique()),
            "nonfinite_values": int((~np.isfinite(native)).sum()),
            "invalid_rows_hard_validator": result.invalid_rows,
            "invalid_row_rate_hard_validator": result.invalid_rate,
            "invalid_rows_by_class": invalid_by_class,
            "binary_violations": int(sum(strict_binary_counts.values())),
            "internal_exact_duplicate_rows": row_hash_duplicates,
            "exact_duplicate_rows_vs_train_fit": int(sum(cross_train.values())),
            "unresolved_flow_iat_min_minus_one": result.unresolved_sentinel_count,
            "train_monitor_access": "existing descriptive audit table only",
            "test_csv_read": False,
        })

    outputs[0].write_text(
        json.dumps({"experiment_id": config["models"]["A"]["checkpoint"], "tag": args.tag, "models": summaries,
                    "validation_schema": "plausibility_constraints_v2_2_proposed",
                    "test_csv_read": False}, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    pd.DataFrame(rules).to_csv(outputs[1], index=False)
    pd.DataFrame(binary_rows).to_csv(outputs[2], index=False)
    pd.DataFrame(distributions).to_csv(outputs[3], index=False)
    print(json.dumps(summaries, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

