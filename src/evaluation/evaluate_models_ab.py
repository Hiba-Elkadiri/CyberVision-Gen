"""Preliminary A0/B comparison against train only using the corrected validator."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/evaluation"))
from constraint_validator import validate_frame  # noqa: E402
from evaluate_model_a import sample_real_by_class  # noqa: E402


def main():
    params = json.loads((ROOT / "data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
    features = params["selected_features"]
    train_path = ROOT / "data/processed/train.csv"
    real_by_class = sample_real_by_class(train_path, features, cap=1000, seed=73)
    model_files = {
        "A0": (ROOT / "data/synthetic/model_a_samples_standardized.csv",
               ROOT / "data/synthetic/model_a_samples.csv"),
        "B": (ROOT / "data/synthetic/model_b_samples_standardized.csv",
              ROOT / "data/synthetic/model_b_samples.csv"),
    }
    metrics, ks_class_rows, ks_feature_rows, audit_rows, per_class_rows = [], [], [], [], []
    corr_by_model = {}
    real_balanced = np.concatenate([real_by_class[c] for c in sorted(real_by_class)], axis=0)
    real_corr = np.nan_to_num(np.corrcoef(real_balanced, rowvar=False), nan=0.0)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)

    for model_name, (std_path, raw_path) in model_files.items():
        syn_std = pd.read_csv(std_path, low_memory=False)
        syn_raw = pd.read_csv(raw_path, low_memory=False)
        classes = sorted(syn_std.Label.astype(str).unique())
        if set(classes) != set(real_by_class):
            raise ValueError(f"Classes {model_name} non identiques à la référence train.")
        per_class_ks = {}
        for label in classes:
            syn = syn_std.loc[syn_std.Label.astype(str) == label, features].to_numpy(dtype=np.float64)
            real = real_by_class[label]
            score = {feature: float(ks_2samp(real[:, j], syn[:, j]).statistic)
                     for j, feature in enumerate(features)}
            per_class_ks[label] = score
            ks_class_rows.append({"model": model_name, "class": label,
                                  "real_train_sample_n": len(real), "synthetic_n": len(syn),
                                  "mean_marginal_ks": float(np.mean(list(score.values()))),
                                  "median_marginal_ks": float(np.median(list(score.values()))),
                                  "max_marginal_ks": float(np.max(list(score.values())))})
            val = validate_frame(syn_raw.loc[syn_raw.Label.astype(str) == label], features)
            rec = val.records[val.records.group == "__all__"]
            for _, r in rec.iterrows():
                audit_rows.append({"model": model_name, "class": label,
                                   "rule_type": r.rule_type,
                                   "variable_or_relation": r.variable_or_relation,
                                   "hard_constraint": bool(r.hard_constraint),
                                   "rows": int(r.rows), "violation_count": int(r.violation_count),
                                   "violation_rate": float(r.violation_rate),
                                   "unresolved_sentinel_count": int(r.unresolved_sentinel_count)})
            per_class_rows.append({"model": model_name, "class": label,
                                   "rows": val.rows, "invalid_rows": val.invalid_rows,
                                   "invalid_row_rate": val.invalid_rate,
                                   "unresolved_sentinel_count": val.unresolved_sentinel_count,
                                   "within_synthetic_duplicate_rate": float(
                                       syn_std.loc[syn_std.Label.astype(str) == label, features]
                                       .duplicated().mean())})

        feature_ks = {feature: float(np.mean([per_class_ks[c][feature] for c in classes]))
                      for feature in features}
        for feature in features:
            ks_feature_rows.append({"model": model_name, "feature": feature,
                                    "mean_ks_across_classes": feature_ks[feature],
                                    "max_ks_across_classes": max(per_class_ks[c][feature] for c in classes)})
        syn_balanced = syn_std[features].to_numpy(dtype=np.float64)
        syn_corr = np.nan_to_num(np.corrcoef(syn_balanced, rowvar=False), nan=0.0)
        corr_gap = float(np.linalg.norm(real_corr - syn_corr, ord="fro") / np.sqrt(len(features)))
        corr_by_model[model_name] = syn_corr

        synth_hashes = set(pd.util.hash_pandas_object(syn_std[features], index=False).astype("uint64"))
        train_duplicate_hashes = set()
        for chunk in pd.read_csv(train_path, chunksize=50000, low_memory=False):
            hashes = pd.util.hash_pandas_object(chunk[features], index=False).astype("uint64")
            train_duplicate_hashes.update(synth_hashes.intersection(hashes.tolist()))
        duplicate_train = len(train_duplicate_hashes) / max(1, len(syn_std))
        duplicate_within = float(syn_std[features].duplicated().mean())
        validator_all = validate_frame(syn_raw, features)
        metrics.append({
            "model": model_name, "synthetic_rows": len(syn_std), "classes": len(classes),
            "mean_marginal_ks_class_feature": float(np.mean([x["mean_marginal_ks"] for x in ks_class_rows
                                                               if x["model"] == model_name])),
            "normalized_correlation_frobenius_gap": corr_gap,
            "invalid_rows": validator_all.invalid_rows,
            "hard_constraint_invalid_row_rate": validator_all.invalid_rate,
            "exact_duplicate_rate_with_train": duplicate_train,
            "exact_duplicate_rate_within_synthetic": duplicate_within,
            "unresolved_flow_iat_min_sentinel_count": validator_all.unresolved_sentinel_count,
            "comparison_reference": "train only; test.csv not read",
        })

    pd.DataFrame(metrics).to_csv(ROOT / "results/tables/model_ab_quality_comparison.csv", index=False)
    pd.DataFrame(ks_class_rows).to_csv(ROOT / "results/tables/model_ab_marginal_ks_by_class.csv", index=False)
    pd.DataFrame(ks_feature_rows).to_csv(ROOT / "results/tables/model_ab_marginal_ks_by_feature.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(ROOT / "results/tables/model_ab_constraint_violations.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(ROOT / "results/tables/model_ab_plausibility_by_class.csv", index=False)
    pd.DataFrame(real_corr, index=features, columns=features).to_csv(
        ROOT / "results/tables/model_ab_real_train_correlations.csv")
    for name, corr in corr_by_model.items():
        pd.DataFrame(corr, index=features, columns=features).to_csv(
            ROOT / f"results/tables/model_{name.lower()}_correlations_corrected_eval.csv")
    report = """# Évaluation préliminaire A0/B (train uniquement)

Ces métriques comparent A0 et B avec le même échantillon train par classe, le validateur corrigé, les mêmes 100 générations par classe et les mêmes mesures KS, corrélation, violations et doublons exacts. `test.csv` n'a pas été lu. Les contraintes d'audit `count ≤ paquets` figurent dans les tableaux détaillés; elles ne sont pas ajoutées à la loss B v1.

Consulter `model_ab_quality_comparison.csv`, `model_ab_constraint_violations.csv`, `model_ab_plausibility_by_class.csv` et les tables KS/corrélation pour les résultats effectifs. Les taux A0 antérieurs provenant de son ancien `constraint_report` ne sont pas réutilisés.
"""
    (ROOT / "reports/model_ab_preliminary_evaluation.md").write_text(report, encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print("Rapport : reports/model_ab_preliminary_evaluation.md")


if __name__ == "__main__":
    main()
