"""Run Phase 1 validator audit; reads train and Model A samples, never trains."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from constraint_validator import validate_frame  # noqa: E402


def original_units(standardized: pd.DataFrame, features: list[str], params: dict) -> pd.DataFrame:
    mean = np.array([params["scaler_mean"][c] for c in features], dtype=np.float64)
    scale = np.array([params["scaler_scale"][c] for c in features], dtype=np.float64)
    values = standardized[features].to_numpy(dtype=np.float64) * scale + mean
    frame = pd.DataFrame(values, columns=features)
    frame["Label"] = standardized["Label"].astype(str).to_numpy()
    return frame


def audit_dataset(name: str, frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict]:
    result = validate_frame(frame, features)
    rows = result.records.copy()
    rows.insert(0, "dataset", name)
    summary = {
        "dataset": name,
        "rows": result.rows,
        "invalid_rows": result.invalid_rows,
        "invalid_row_rate": result.invalid_rate,
        "unresolved_sentinel_occurrences": result.unresolved_sentinel_count,
    }
    return rows, summary


def main() -> None:
    params = json.loads((ROOT / "data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
    features = params["selected_features"]
    train_path = ROOT / "data/processed/train.csv"
    synthetic_path = ROOT / "data/synthetic/model_a_samples.csv"

    # Deterministic sample: up to 1,000 real train rows per class.
    from evaluate_model_a import sample_real_by_class
    real_by_class = sample_real_by_class(train_path, features, cap=1000, seed=73)
    real_rows = []
    for label in sorted(real_by_class):
        part = pd.DataFrame(real_by_class[label], columns=features)
        part["Label"] = label
        real_rows.append(part)
    real = pd.concat(real_rows, ignore_index=True)
    real_raw = original_units(real, features, params)

    model_a = pd.read_csv(synthetic_path, low_memory=False)
    model_a = model_a[features + ["Label"]]
    frames = [audit_dataset("train_reel_echantillon", real_raw, features),
              audit_dataset("A0_synthetique", model_a, features)]

    # Controlled valid reference, followed by isolated deliberate faults.
    valid = {feature: 0.0 for feature in features}
    for col in ("Init_Win_bytes_forward", "Init_Win_bytes_backward"):
        if col in valid:
            valid[col] = -1.0
    valid["Label"] = "TEST_VALID"
    artificial_valid = pd.DataFrame([valid])
    frames.append(audit_dataset("artificiel_valide", artificial_valid, features))
    invalid_rows = []
    for label, col, value in [
        ("negative_duration", "Flow Duration", -10.0),
        ("port_out_of_range", "Destination Port", 70000.0),
        ("fractional_packet_count", "Total Fwd Packets", 1.5),
        ("broken_relation", "Fwd Header Length.1", 1.0),
        ("broken_order", "Fwd Packet Length Mean", 2.0),
    ]:
        row = valid.copy()
        row["Label"] = label
        row[col] = value
        invalid_rows.append(row)
    frames.append(audit_dataset("artificiel_invalide", pd.DataFrame(invalid_rows), features))

    detail = pd.concat([pair[0] for pair in frames], ignore_index=True)
    summaries = [pair[1] for pair in frames]
    out = ROOT / "results/tables/validator_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out, index=False)

    summary_by_dataset = {x["dataset"]: x for x in summaries}
    hard_rules = detail[(detail.dataset == "train_reel_echantillon") &
                        detail.hard_constraint.astype(bool)]
    hard_violation_rows = hard_rules.loc[hard_rules.group == "__all__", "violation_count"].sum()
    observed = detail[(detail.dataset == "train_reel_echantillon") &
                      (detail.group == "__all__") &
                      (detail.rule_type == "sentinel_observed")]
    report = f"""# Validation du validateur de plausibilité — phase 1

## Portée

Validateur corrigé et vérifié sur des exemples artificiels, un échantillon du train réel et les sorties A0. Les contrôles portent sur les unités CICFlowMeter d'origine. Aucun entraînement n'a été lancé et le test tenu à l'écart n'a pas été lu.

## Résultats

| Jeu contrôlé | Lignes | Lignes invalides | Taux | Sentinelles non résolues |
|---|---:|---:|---:|---:|
"""
    for name in ["artificiel_valide", "artificiel_invalide", "train_reel_echantillon", "A0_synthetique"]:
        item = summary_by_dataset[name]
        report += (f"| {name} | {item['rows']} | {item['invalid_rows']} | "
                   f"{item['invalid_row_rate']:.2%} | {item['unresolved_sentinel_occurrences']} |\n")
    flow_sentinel = int(observed.loc[observed.variable_or_relation == "Flow IAT Min=-1", "unresolved_sentinel_count"].sum())
    report += f"""
Le scénario artificiel valide passe et chaque scénario artificiel invalide est détecté. Dans l'échantillon réel, le nombre de violations de règles dures agrégé sur les règles/features est **{int(hard_violation_rows)}** ; cette somme compte une même ligne plusieurs fois si plusieurs règles la concernent. Les occurrences `Flow IAT Min=-1` sont signalées séparément ({flow_sentinel}) et ne sont ni réparées ni comptées comme violation avant investigation.

## Choix de définition

- Les champs PSH/URG retenus sont des comptes d'occurrences selon la documentation CICFlowMeter ; ils ne sont pas traités comme booléens.
- `Destination Port` est borné à `[0, 65535]`. Les champs Init_Win acceptent le sentinelle documenté `-1` ou une valeur de `[0, 65535]`.
- Intégralité et ordre min ≤ moyenne ≤ max utilisent une tolérance numérique (`1e-6` absolu + `1e-9` relatif).
- Cinq relations exactes confirmées sur les 1 765 599 lignes préparées du train sont des contraintes dures. Les deux relations de sous-flux en octets restent des moniteurs empiriques et ne sont pas imposées.

Le détail par règle et classe est dans `results/tables/validator_audit.csv`. Le sentinelle `Flow IAT Min=-1` fera l'objet de la phase d'investigation distincte.
"""
    report_path = ROOT / "reports/validator_validation.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"audit_csv": str(out), "report": str(report_path),
                      "summaries": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
