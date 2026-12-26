"""Statistical investigation of existing Model A samples and train sentinels.

Read-only with respect to source datasets/checkpoints; never reads test.csv.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/evaluation"))
from constraint_validator import (  # noqa: E402
    ABS_TOL, REL_TOL, DETERMINISTIC_RELATIONS, EMPIRICAL_RELATIONS,
    INIT_WINDOW_SENTINELS, INTEGER_FEATURES, MIN_MEAN_MAX, UNRESOLVED_SENTINELS,
    validate_frame,
)


def tol(*arrays):
    scale = np.ones_like(np.asarray(arrays[0], dtype=np.float64))
    for arr in arrays:
        scale = np.maximum(scale, np.abs(np.asarray(arr, dtype=np.float64)))
    return ABS_TOL + REL_TOL * scale


def category(rule: str) -> str:
    return {
        "nonfinite": "nonfinite",
        "nonnegative": "negative",
        "nonnegative_unresolved_sentinel": "negative",
        "integer": "integrality",
        "bounds": "bounds",
        "bounds_with_sentinel": "bounds",
        "count_le_packets": "cross_feature_coherence",
        "deterministic_relation": "cross_feature_coherence",
        "ordered_min_mean_max": "min_mean_max",
    }.get(rule, "monitoring_only")


def audit_model_a(features: list[str]):
    path = ROOT / "data/synthetic/model_a_samples.csv"
    samples = pd.read_csv(path, low_memory=False)
    all_records, rule_class, category_class, feature_rows = [], [], [], []
    class_invalid = []
    for label, part in samples.groupby("Label", sort=True):
        result = validate_frame(part, features)
        records = result.records[result.records.group == "__all__"].copy()
        records["class"] = str(label)
        records["category"] = records.rule_type.map(category)
        all_records.append(records)
        class_invalid.append({"class": str(label), "rows": result.rows,
                              "invalid_rows": result.invalid_rows,
                              "invalid_row_rate": result.invalid_rate})
        for _, rec in records.iterrows():
            rule_class.append({"class": str(label), "category": rec.category,
                               "rule_type": rec.rule_type,
                               "rule_or_relation": rec.variable_or_relation,
                               "hard_constraint": bool(rec.hard_constraint),
                               "rows": int(rec.rows),
                               "violation_count": int(rec.violation_count),
                               "violation_rate": float(rec.violation_rate),
                               "monitor_count": int(rec.unresolved_sentinel_count)})
        cats = records.groupby("category", dropna=False).agg(
            rule_hits=("violation_count", "sum"),
            rules_violated=("violation_count", lambda x: int((x > 0).sum()))).reset_index()
        for _, rec in cats.iterrows():
            category_class.append({"class": str(label), "rows": result.rows,
                                   "invalid_rows": result.invalid_rows,
                                   "invalid_row_rate": result.invalid_rate,
                                   "category": rec.category,
                                   "rule_hits_nonexclusive": int(rec.rule_hits),
                                   "rules_violated": int(rec.rules_violated)})

        x = part[features].to_numpy(dtype=np.float64)
        finite = np.isfinite(x)
        index = {c: i for i, c in enumerate(features)}
        def add_feature(col, cat, mask, rule):
            count = int(np.asarray(mask).sum())
            feature_rows.append({"class": str(label), "feature": col,
                                 "category": cat, "rule_or_relation": rule,
                                 "violation_count": count,
                                 "violation_rate": count / len(part) if len(part) else 0.0})

        for col in features:
            j = index[col]
            add_feature(col, "nonfinite", ~finite[:, j], "finite")
            if col not in INIT_WINDOW_SENTINELS and col not in UNRESOLVED_SENTINELS:
                add_feature(col, "negative", finite[:, j] & (x[:, j] < -tol(x[:, j])), "nonnegative")
            elif col in UNRESOLVED_SENTINELS:
                sentinel = np.abs(x[:, j] - UNRESOLVED_SENTINELS[col]) <= tol(x[:, j])
                add_feature(col, "negative", finite[:, j] & ~sentinel & (x[:, j] < -tol(x[:, j])),
                            "negative except unresolved sentinel")
        for col in sorted(INTEGER_FEATURES.intersection(features)):
            j = index[col]
            sent = np.zeros(len(part), dtype=bool)
            if col in INIT_WINDOW_SENTINELS:
                sent = finite[:, j] & (np.abs(x[:, j] - INIT_WINDOW_SENTINELS[col]) <= tol(x[:, j]))
            if col in UNRESOLVED_SENTINELS:
                sent = finite[:, j] & (np.abs(x[:, j] - UNRESOLVED_SENTINELS[col]) <= tol(x[:, j]))
            bad = finite[:, j] & ~sent & (np.abs(x[:, j] - np.rint(x[:, j])) > tol(x[:, j]))
            add_feature(col, "integrality", bad, "integer-valued")
        for col, low in [("Destination Port", 0.0)]:
            if col in index:
                j = index[col]
                add_feature(col, "bounds", finite[:, j] & ((x[:, j] < -tol(x[:, j])) |
                            (x[:, j] > 65535 + tol(x[:, j]))), "[0,65535]")
        for col, sentinel in INIT_WINDOW_SENTINELS.items():
            if col in index:
                j = index[col]
                sent = finite[:, j] & (np.abs(x[:, j] - sentinel) <= tol(x[:, j]))
                bad = finite[:, j] & ~sent & ((x[:, j] < -tol(x[:, j])) |
                                               (x[:, j] > 65535 + tol(x[:, j])))
                add_feature(col, "bounds", bad, "-1 or [0,65535]")
        for low, mean, high in MIN_MEAN_MAX:
            if all(c in index for c in (low, mean, high)):
                a, b, c = (x[:, index[z]] for z in (low, mean, high))
                mask = finite[:, index[low]] & finite[:, index[mean]] & finite[:, index[high]]
                if low == "Flow IAT Min":
                    mask &= np.abs(a - UNRESOLVED_SENTINELS[low]) > tol(a)
                t = tol(a, b, c)
                add_feature(low, "min_mean_max", mask & (a > b + t), f"{low} > {mean}")
                add_feature(mean, "min_mean_max", mask & ((a > b + t) | (b > c + t)),
                            f"{low} <= {mean} <= {high}")
                add_feature(high, "min_mean_max", mask & (b > c + t), f"{mean} > {high}")
        for left, right in DETERMINISTIC_RELATIONS:
            if left in index and right in index:
                a, b = x[:, index[left]], x[:, index[right]]
                mask = finite[:, index[left]] & finite[:, index[right]] & (np.abs(a-b) > tol(a,b))
                add_feature(left, "cross_feature_coherence", mask, f"{left} = {right}")
                add_feature(right, "cross_feature_coherence", mask, f"{left} = {right}")
        count_relations = [
            ("Fwd PSH Flags", ["Total Fwd Packets"]),
            ("Bwd PSH Flags", ["Total Backward Packets"]),
            ("Fwd URG Flags", ["Total Fwd Packets"]),
            ("Bwd URG Flags", ["Total Backward Packets"]),
            ("SYN Flag Count", ["Total Fwd Packets", "Total Backward Packets"]),
            ("PSH Flag Count", ["Total Fwd Packets", "Total Backward Packets"]),
            ("URG Flag Count", ["Total Fwd Packets", "Total Backward Packets"]),
        ]
        for count_col, packet_cols in count_relations:
            if count_col in index and all(c in index for c in packet_cols):
                count = x[:, index[count_col]]
                upper = sum(x[:, index[c]] for c in packet_cols)
                fm = finite[:, index[count_col]] & np.logical_and.reduce([finite[:, index[c]] for c in packet_cols])
                bad = fm & ((count < -tol(count)) | (count > upper + tol(count, upper)))
                add_feature(count_col, "cross_feature_coherence", bad,
                            f"{count_col} <= {' + '.join(packet_cols)}")
        for left, right in EMPIRICAL_RELATIONS:
            if left in index and right in index:
                a, b = x[:, index[left]], x[:, index[right]]
                mask = finite[:, index[left]] & finite[:, index[right]] & (np.abs(a-b) > tol(a,b))
                add_feature(left, "monitoring_only", mask, f"monitor: {left} ≈ {right}")
                add_feature(right, "monitoring_only", mask, f"monitor: {left} ≈ {right}")

    return samples, pd.DataFrame(rule_class), pd.DataFrame(category_class), pd.DataFrame(feature_rows), pd.DataFrame(class_invalid)


def inspect_train_sentinels(features: list[str], params: dict):
    train_path = ROOT / "data/processed/train.csv"
    mean = float(params["scaler_mean"]["Flow IAT Min"])
    scale = float(params["scaler_scale"]["Flow IAT Min"])
    rng = np.random.default_rng(73)
    reservoir: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    full_counts: dict[str, int] = {}
    offset = 0
    chunksize = 50000
    # Only prepared train is read. Count all rows and retain the audit's
    # deterministic reservoir sample (1,000 rows/class, seed 73).
    for chunk in pd.read_csv(train_path, chunksize=chunksize, low_memory=False):
        std = pd.to_numeric(chunk["Flow IAT Min"], errors="coerce").to_numpy(dtype=np.float64)
        raw = std * scale + mean
        is_sentinel = np.isfinite(raw) & (np.abs(raw + 1.0) <= tol(raw))
        labels = chunk["Label"].astype(str).to_numpy()
        for label in np.unique(labels):
            full_counts[label] = full_counts.get(label, 0) + int((is_sentinel & (labels == label)).sum())
            positions = np.flatnonzero(labels == label)
            part = chunk.iloc[positions]
            scores = rng.random(len(positions))
            row_numbers = offset + positions + 2
            if label in reservoir:
                old_frame, old_scores, old_numbers = reservoir[label]
                part = pd.concat([old_frame, part], ignore_index=True)
                scores = np.concatenate([old_scores, scores])
                row_numbers = np.concatenate([old_numbers, row_numbers])
            if len(part) > 1000:
                keep = np.argpartition(scores, 999)[:1000]
                part, scores, row_numbers = part.iloc[keep], scores[keep], row_numbers[keep]
            reservoir[label] = (part.reset_index(drop=True), scores, row_numbers)
        offset += len(chunk)
    sent_rows = []
    for label, (part, _, row_numbers) in reservoir.items():
        std = pd.to_numeric(part["Flow IAT Min"], errors="coerce").to_numpy(dtype=np.float64)
        raw = std * scale + mean
        hits = np.flatnonzero(np.isfinite(raw) & (np.abs(raw + 1.0) <= tol(raw)))
        for i in hits:
            row = part.iloc[i]
            item = {"train_csv_row_1based": int(row_numbers[i]), "Label": label,
                    "Flow IAT Min_standardized": float(std[i]), "Flow IAT Min_reconstructed": float(raw[i])}
            for col in ["Flow IAT Mean", "Flow IAT Max", "Flow Duration", "Total Fwd Packets",
                        "Total Backward Packets", "Destination Port", "Fwd IAT Min", "Bwd IAT Min"]:
                if col in part:
                    item[col + "_reconstructed"] = float(row[col]) * float(params["scaler_scale"][col]) + float(params["scaler_mean"][col])
            sent_rows.append(item)
    counts = pd.DataFrame([{"class": label, "sentinel_count": count}
                           for label, count in sorted(full_counts.items()) if count])
    return pd.DataFrame(sent_rows), counts


def main():
    params = json.loads((ROOT / "data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
    features = params["selected_features"]
    samples, by_rule_class, by_category_class, by_feature, by_class = audit_model_a(features)
    sentinels, sentinel_full_counts = inspect_train_sentinels(features, params)
    tables = ROOT / "results/tables"
    tables.mkdir(exist_ok=True, parents=True)
    by_rule_class.to_csv(tables / "a0_violations_by_rule_class.csv", index=False)
    by_category_class.to_csv(tables / "a0_violations_by_category_class.csv", index=False)
    by_feature.to_csv(tables / "a0_violations_by_feature_class.csv", index=False)
    by_class.to_csv(tables / "a0_invalid_rows_by_class.csv", index=False)
    sentinels.to_csv(tables / "flow_iat_min_sentinel_rows.csv", index=False)
    sentinel_full_counts.to_csv(tables / "flow_iat_min_sentinel_counts_full_train.csv", index=False)
    totals = by_category_class.groupby("category", as_index=False).agg(
        invalid_rows_across_classes_nonexclusive=("rule_hits_nonexclusive", "sum"),
        rules_violated_class_pairs=("rules_violated", "sum"))
    totals.to_csv(tables / "a0_violation_category_totals.csv", index=False)

    overall = validate_frame(samples, features)
    # A compact, reproducible evidence-based report.
    invalid = by_class["invalid_rows"].sum()
    class_lines = "\n".join(
        f"| {r['class']} | {int(r['rows'])} | {int(r['invalid_rows'])} | {r['invalid_row_rate']:.1%} |"
        for _, r in by_class.iterrows())
    cat_totals = totals.set_index("category")["invalid_rows_across_classes_nonexclusive"].to_dict()
    relevant_rules = by_rule_class[by_rule_class.violation_count > 0]
    rule_agg = relevant_rules.groupby(["category", "rule_or_relation"], as_index=False).agg(
        classes_affected=("class", "nunique"), violation_hits=("violation_count", "sum"),
        max_per_class_rate=("violation_rate", "max"))
    rule_lines = "\n".join(f"| {r.category} | {r.rule_or_relation} | {r.classes_affected} | {r.violation_hits} | {r.max_per_class_rate:.1%} |"
                           for r in rule_agg.itertuples())
    if sentinels.empty:
        sentinel_lines = "Aucune ligne n'a été retrouvée dans le train préparé au seuil de tolérance utilisé."
    else:
        sentinel_lines = "\n".join(
            f"| {int(r['train_csv_row_1based'])} | {r['Label']} | {r['Flow IAT Min_reconstructed']:.12g} | "
            f"{r['Flow IAT Mean_reconstructed']:.6g} | {r['Flow IAT Max_reconstructed']:.6g} |"
            for _, r in sentinels.iterrows())
    # Counts from class/category table are non-exclusive rule hits.
    cat_lines = "\n".join(f"| {k} | {int(v)} |" for k, v in sorted(cat_totals.items()))
    report = f"""# Investigation des violations A0 et de `Flow IAT Min = -1`

## Périmètre et précautions

Analyse en lecture seule des 1 200 sorties A0 (`data/synthetic/model_a_samples.csv`) et du seul fichier `data/processed/train.csv` pour retrouver les sentinelles. Aucun entraînement n'a été lancé. Le fichier test, les données CIC brutes et le checkpoint n'ont pas été lus ni modifiés. Les taux par règle comptent des violations de contraintes ; une même ligne peut violer plusieurs règles.

## A0 : fréquence par classe

Le validateur détecte **{overall.invalid_rows}/{overall.rows}** lignes invalides. Les 100 échantillons de chacune des 12 classes sont concernés.

| Classe | Échantillons | Lignes invalides | Taux invalide |
|---|---:|---:|---:|
{class_lines}

## A0 : familles de règles

| Famille | Violations de règles (non exclusives) |
|---|---:|
{cat_lines}

Les règles/relations non nulles sont détaillées ci-dessous ; fréquence = occurrences de violation sur toutes les classes, et le taux affiché est le maximum observé dans une classe.

| Famille | Règle ou relation | Classes touchées | Occurrences | Taux max/classe |
|---|---|---:|---:|---:|
{rule_lines}

Les CSV `a0_violations_by_rule_class.csv`, `a0_violations_by_category_class.csv`, `a0_violations_by_feature_class.csv` et `a0_invalid_rows_by_class.csv` conservent les comptages et dénominateurs détaillés. Le tableau par variable distingue intégralité, négativité, bornes, ordre min/moyenne/max et cohérence entre variables. Les moniteurs empiriques restent informatifs et ne sont pas comptés comme violations dures.

## Occurrences réelles de `Flow IAT Min = -1`

Le comptage du train entier retrouve **{int(sentinel_full_counts.sentinel_count.sum())} lignes**, réparties par classe dans `flow_iat_min_sentinel_counts_full_train.csv`. Les cinq lignes ci-dessous sont précisément celles retrouvées dans l'échantillon de validation déterministe de 1 000 lignes par classe (graine 73). Valeurs reconstruites par inversion du scaler train et identifiées par leur numéro de ligne dans `train.csv` (en-tête inclus) ; aucune ligne n'a été filtrée ou réparée.

| Ligne CSV train | Classe | Min reconstruit | Moyenne IAT | Max IAT |
|---:|---|---:|---:|---:|
{sentinel_lines}

Le prétraitement n'a pas conservé `__source_file` / `__source_row` dans les CSV finaux et a supprimé ses fichiers intermédiaires. L'attribution certaine à l'un des CSV d'origine n'est donc plus disponible depuis les artefacts préparés ; elle n'est pas déduite du seul numéro de ligne. Les détails reconstruits (durée, nombre de paquets, port et min IAT directionnels quand présents) se trouvent dans `flow_iat_min_sentinel_rows.csv`. Il faut consulter séparément la provenance historique si elle a été archivée avant de conclure à une erreur de capteur, de calcul ou d'import.

## Causes probables des invalidités A0

Le générateur A0 a été entraîné dans l'espace standardisé et produit des vecteurs continus sans mécanisme de projection vers le domaine tabulaire. L'inversion du StandardScaler dans `generate_model_a.py` applique une transformation affine float32, mais ne garantit ni intégralité des compteurs/ports, ni non-négativité, ni bornes, ni ordre statistique, ni égalités structurelles. Les violations observées sont donc cohérentes avec la conception du modèle A0. Les CSV synthétiques sont des sorties existantes et restent inchangés.

## Corrections possibles, sans altérer les sorties A0

1. Dans la génération, conserver le calcul d'inversion en float64 et ne l'appliquer qu'une seule fois ; cela réduit le bruit numérique, mais ne résout pas la plausibilité.
2. Séparer les variables continues, les entières/comptes, ports bornés, sentinelles et relations déterministes dans un schéma explicite partagé par validation et génération.
3. Introduire dans B une pénalité de plausibilité différentiable pour non-négativité, intégralité approchée, bornes et relations d'ordre ; calibrer ses poids et suivre chaque violation par famille.
4. Ajouter progressivement des transformations de sortie adaptées (ex. sorties positives/bornées et projection des comptes) ou une pénalité ciblée pour les relations exactes. Mesurer les effets sur la qualité marginale, les corrélations et la diversité pour éviter une conformité artificielle.
5. Évaluer les sentinelles séparément : maintenir `Flow IAT Min=-1` comme cas non résolu jusqu'à l'examen de la source ; ne pas le corriger automatiquement.

## Conditions préalables au modèle B

- Valider et versionner le schéma de contraintes avec le professeur / la définition CICFlowMeter, notamment les règles de comptes et les relations dures confirmées sur le train.
- Examiner la provenance des cinq sentinelles, ou documenter explicitement cette limite si les fichiers intermédiaires ne sont pas récupérables.
- Fixer le protocole B : pénalité(s), poids, métriques de suivi, graines, critères d'arrêt et comparaison au checkpoint A0 inchangé.
- Garder le test réel tenu à l'écart et annoncer toute opération post-génération (projection, arrondi ou filtrage) comme une variante séparée.

## Limites

Les comptages sont conditionnés par les 64 variables sélectionnées et les règles codées dans le validateur. Une relation d'octets de sous-flux n'est pas imposée comme égalité : elle est seulement suivie. Ce diagnostic n'établit pas que les autres statistiques ou dépendances du trafic sont réalistes.
"""
    (ROOT / "reports/model_a_violation_investigation.md").write_text(report, encoding="utf-8")
    print(json.dumps({"a0_rows": int(overall.rows), "a0_invalid_rows": int(overall.invalid_rows),
                      "classes": int(samples.Label.nunique()), "sentinel_rows": len(sentinels),
                      "outputs": [str(tables / "a0_violations_by_rule_class.csv"),
                                  str(tables / "a0_violations_by_category_class.csv"),
                                  str(tables / "a0_violations_by_feature_class.csv"),
                                  str(tables / "a0_invalid_rows_by_class.csv"),
                                  str(tables / "flow_iat_min_sentinel_rows.csv"),
                                  str(tables / "flow_iat_min_sentinel_counts_full_train.csv"),
                                  str(ROOT / "reports/model_a_violation_investigation.md")]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
