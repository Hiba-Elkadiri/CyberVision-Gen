"""Compare Model A samples with training data; the held-out test is never read."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def sample_real_by_class(path: Path, features: list[str], cap: int = 1000,
                         chunksize: int = 50000, seed: int = 73):
    rng = np.random.default_rng(seed)
    reservoir: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        values = chunk[features].to_numpy(dtype=np.float64, copy=True)
        for label in np.unique(labels):
            rows = values[labels == label]
            scores = rng.random(len(rows))
            if label in reservoir:
                old_rows, old_scores = reservoir[label]
                rows = np.concatenate((old_rows, rows))
                scores = np.concatenate((old_scores, scores))
            if len(rows) > cap:
                keep = np.argpartition(scores, cap - 1)[:cap]
                rows, scores = rows[keep], scores[keep]
            reservoir[label] = (rows, scores)
    return {label: reservoir[label][0] for label in reservoir}


def constraint_report(raw: pd.DataFrame, features: list[str]):
    n = len(raw)
    row_violation = np.zeros(n, dtype=bool)
    records = []

    def add(name: str, bad: np.ndarray):
        bad = np.asarray(bad, dtype=bool)
        row_violation[:] |= bad
        records.append({"constraint": name, "violations": int(bad.sum()),
                        "examples": n, "violation_rate": float(bad.mean()) if n else 0.0})

    nonnegative = [c for c in features if not c.startswith("Init_Win_bytes_")]
    for col in nonnegative:
        add(f"nonnegative::{col}", raw[col].to_numpy() < 0)

    integer_cols = [
        "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets",
        "Fwd Packet Length Max", "Fwd Packet Length Min", "Bwd Packet Length Max",
        "Bwd Packet Length Min", "Fwd IAT Total", "Fwd IAT Max", "Fwd IAT Min",
        "Bwd IAT Total", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
        "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Fwd Header Length.1",
        "Bwd Header Length", "Min Packet Length", "Max Packet Length", "FIN Flag Count",
        "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
        "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Subflow Fwd Packets",
        "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
        "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
        "min_seg_size_forward",
    ]
    integer_cols = [c for c in integer_cols if c in features]
    for col in integer_cols:
        values = raw[col].to_numpy()
        add(f"integer::{col}", np.abs(values - np.rint(values)) > 1e-6)

    for col in ["Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags"]:
        if col in features:
            add(f"binary::{col}", ~np.isin(raw[col].to_numpy(), [0.0, 1.0]))

    triples = [
        ("Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max"),
        ("Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max"),
        ("Min Packet Length", "Packet Length Mean", "Max Packet Length"),
        ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"),
        ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max"),
        ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max"),
        ("Active Min", "Active Mean", "Active Max"),
        ("Idle Min", "Idle Mean", "Idle Max"),
    ]
    for low, mean, high in triples:
        if all(c in features for c in (low, mean, high)):
            add(f"order::{low} <= {mean} <= {high}",
                (raw[low].to_numpy() > raw[mean].to_numpy()) |
                (raw[mean].to_numpy() > raw[high].to_numpy()))

    equalities = [
        ("Total Length of Fwd Packets", "Subflow Fwd Bytes"),
        ("Total Length of Bwd Packets", "Subflow Bwd Bytes"),
        ("Total Fwd Packets", "Subflow Fwd Packets"),
        ("Total Backward Packets", "Subflow Bwd Packets"),
    ]
    for left, right in equalities:
        if left in features and right in features:
            a, b = raw[left].to_numpy(), raw[right].to_numpy()
            tolerance = np.maximum(1.0, 0.01 * np.maximum(np.abs(a), np.abs(b)))
            add(f"coherence::{left} ≈ {right}", np.abs(a - b) > tolerance)

    records.append({"constraint": "any_applicable_constraint",
                    "violations": int(row_violation.sum()), "examples": n,
                    "violation_rate": float(row_violation.mean()) if n else 0.0})
    return pd.DataFrame(records)


def main():
    params = json.loads(Path("data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
    features = params["selected_features"]
    train_path = Path("data/processed/train.csv")
    synth_std_path = Path("data/synthetic/model_a_samples_standardized.csv")
    synth_raw_path = Path("data/synthetic/model_a_samples.csv")
    synth_std = pd.read_csv(synth_std_path)
    synth_raw = pd.read_csv(synth_raw_path)
    real_by_class = sample_real_by_class(train_path, features)

    ks_rows = []
    ks_by_class = {}
    for label in sorted(synth_std["Label"].astype(str).unique()):
        syn = synth_std.loc[synth_std["Label"].astype(str) == label, features].to_numpy(dtype=np.float64)
        real = real_by_class[label]
        scores = {feature: float(ks_2samp(real[:, j], syn[:, j]).statistic)
                  for j, feature in enumerate(features)}
        ks_by_class[label] = scores
        ks_rows.append({"class": label, "real_sample_n": len(real), "synthetic_n": len(syn),
                        "mean_marginal_ks": float(np.mean(list(scores.values()))),
                        "median_marginal_ks": float(np.median(list(scores.values()))),
                        "max_marginal_ks": float(np.max(list(scores.values())))})

    feature_rows = []
    for feature in features:
        values = [ks_by_class[label][feature] for label in ks_by_class]
        feature_rows.append({"feature": feature, "mean_ks_across_classes": float(np.mean(values)),
                             "median_ks_across_classes": float(np.median(values)),
                             "max_ks_across_classes": float(np.max(values))})
    class_table = pd.DataFrame(ks_rows)
    feature_table = pd.DataFrame(feature_rows).sort_values("mean_ks_across_classes", ascending=False)

    real_balanced = np.concatenate([real_by_class[c] for c in sorted(real_by_class)], axis=0)
    synthetic_balanced = synth_std[features].to_numpy(dtype=np.float64)
    real_corr = np.nan_to_num(np.corrcoef(real_balanced, rowvar=False), nan=0.0)
    synth_corr = np.nan_to_num(np.corrcoef(synthetic_balanced, rowvar=False), nan=0.0)
    corr_gap = float(np.linalg.norm(real_corr - synth_corr, ord="fro") / np.sqrt(len(features)))

    synth_hashes = set(pd.util.hash_pandas_object(synth_std[features], index=False).astype("uint64").tolist())
    train_duplicate_hashes = set()
    for chunk in pd.read_csv(train_path, chunksize=50000, low_memory=False):
        hashes = pd.util.hash_pandas_object(chunk[features], index=False).astype("uint64")
        train_duplicate_hashes.update(synth_hashes.intersection(hashes.tolist()))
    duplicate_rate = len(train_duplicate_hashes) / max(1, len(synth_std))
    within_hashes = pd.util.hash_pandas_object(synth_std[features], index=False).astype("uint64")
    within_duplicate_rate = float(within_hashes.duplicated().mean())

    constraints = constraint_report(synth_raw, features)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    class_table.to_csv("results/tables/model_a_marginal_ks_by_class.csv", index=False)
    feature_table.to_csv("results/tables/model_a_marginal_ks_by_feature.csv", index=False)
    constraints.to_csv("results/tables/model_a_constraint_violations.csv", index=False)
    pd.DataFrame(real_corr, index=features, columns=features).to_csv(
        "results/tables/model_a_real_train_correlations.csv")
    pd.DataFrame(synth_corr, index=features, columns=features).to_csv(
        "results/tables/model_a_synthetic_correlations.csv")

    fig, ax = plt.subplots(figsize=(12, 6))
    order = class_table.sort_values("mean_marginal_ks")
    ax.barh(order["class"], order["mean_marginal_ks"], color="#5470c6")
    ax.set(xlabel="Distance KS moyenne sur les 64 variables (0 = distributions identiques)",
           title="Modèle A — écart marginal par classe, comparaison au train")
    fig.tight_layout()
    fig.savefig("results/figures/model_a_marginal_ks_by_class.png", dpi=160)
    plt.close(fig)

    summary = {
        "comparison_reference": "échantillon du train uniquement; le test n'a pas été lu",
        "real_sample_per_class_max": 1000,
        "synthetic_sample_count": int(len(synth_std)),
        "classes": int(synth_std["Label"].nunique()),
        "mean_marginal_ks_over_class_feature_pairs": float(class_table["mean_marginal_ks"].mean()),
        "mean_marginal_ks_by_class": dict(zip(class_table["class"], class_table["mean_marginal_ks"])),
        "correlation_frobenius_gap_normalized": corr_gap,
        "exact_duplicate_rate_with_train": duplicate_rate,
        "exact_duplicate_rate_within_synthetic": within_duplicate_rate,
        "applicable_constraint_violation_rate": float(constraints.loc[
            constraints["constraint"] == "any_applicable_constraint", "violation_rate"].iloc[0]),
        "note": "Diagnostics préliminaires, sensibles à la taille d'échantillon. Le modèle A n'a pas de pénalité de plausibilité; les taux de contraintes décrivent ce point de départ, pas un critère entraîné.",
    }
    Path("results/tables/model_a_quality_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Keep the console output safe on Windows terminals using a legacy code page.
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
