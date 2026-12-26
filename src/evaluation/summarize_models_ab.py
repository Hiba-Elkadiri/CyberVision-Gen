"""Build a factual A0/B report from completed evaluation tables only."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main():
    tables = ROOT / "results/tables"
    quality = pd.read_csv(tables / "model_ab_quality_comparison.csv")
    per_class = pd.read_csv(tables / "model_ab_plausibility_by_class.csv")
    violations = pd.read_csv(tables / "model_ab_constraint_violations.csv")
    history = pd.read_csv(tables / "model_b_training_history.csv")
    a0 = quality.set_index("model").loc["A0"]
    b = quality.set_index("model").loc["B"]
    categories = {
        "nonnegative": "valeurs négatives",
        "negative": "valeurs négatives",
        "nonnegative_unresolved_sentinel": "valeurs négatives",
        "integer": "intégralité",
        "bounds": "bornes",
        "bounds_with_sentinel": "bornes",
        "ordered_min_mean_max": "ordre min ≤ moyenne ≤ max",
        "deterministic_relation": "égalités déterministes",
        "count_le_packets": "comptes ≤ paquets (audit)",
        "nonfinite": "valeurs non finies",
    }
    hard = violations[violations.hard_constraint.astype(bool)].copy()
    hard["family"] = hard.rule_type.map(categories).fillna("autre")
    family = hard.groupby(["model", "family"], as_index=False).agg(
        violation_hits_nonexclusive=("violation_count", "sum"),
        rule_class_pairs_violated=("violation_count", lambda x: int((x > 0).sum())))
    wide = family.pivot(index="family", columns="model", values="violation_hits_nonexclusive").fillna(0)
    for name in ("A0", "B"):
        if name not in wide:
            wide[name] = 0
    wide["delta_B_minus_A0"] = wide["B"] - wide["A0"]
    wide = wide.reset_index().rename(columns={"A0": "A0_violation_hits", "B": "B_violation_hits"})
    wide.to_csv(tables / "model_ab_violation_family_summary.csv", index=False)

    rates = per_class.pivot(index="class", columns="model", values="invalid_row_rate").reset_index()
    class_lines = "\n".join(
        f"| {row['class']} | {row.get('A0', 0):.0%} | {row.get('B', 0):.0%} |"
        for _, row in rates.iterrows())
    fam_lines = "\n".join(
        f"| {r['family']} | {int(r['A0_violation_hits'])} | {int(r['B_violation_hits'])} | "
        f"{int(r['delta_B_minus_A0']):+d} |" for _, r in wide.iterrows())
    last = history.iloc[-1]
    sentinel_counts = pd.read_csv(tables / "flow_iat_min_sentinel_counts_full_train.csv")
    train_sentinel_total = int(sentinel_counts.sentinel_count.sum())
    checkpoint = ROOT / "models/model_a_conditional_wgan_gp.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = f"""# Modèle B — entraînement et évaluation préliminaire

## Protocole et intégrité

B a été entraîné pendant {int(history.epoch.max())} époques à partir des seules données `data/processed/train.csv`, avec les 12 classes, un plafond de 5 000 lignes par classe, la graine 42 et les paramètres d'optimisation A0. Les pénalités initiales étaient toutes pondérées à 1, avec `τ=0.1` et plancher d'échelle `α=1.0`. Le test n'a pas été lu. L'évaluation A0/B utilise 100 générations par classe et le même échantillon train de référence par classe; le validateur corrigé est appliqué aux deux.

Le checkpoint A0 a été conservé. SHA-256 après l'expérience : `{sha}`.

Le train préparé conserve {train_sentinel_total} occurrences de `Flow IAT Min = -1`. Aucun des 1 200 échantillons synthétiques A0 ou B n'a cette sentinelle; cela ne résout pas son statut dans les données réelles.

## Résumé quantitatif

| Modèle | KS marginale moyenne (classe × variable) | Écart Frobenius corrélation normalisé | Lignes invalides | Taux invalide | Doublons exacts avec train | Doublons synthétiques internes |
|---|---:|---:|---:|---:|---:|---:|
| A0 | {a0.mean_marginal_ks_class_feature:.6f} | {a0.normalized_correlation_frobenius_gap:.6f} | {int(a0.invalid_rows)}/1 200 | {a0.hard_constraint_invalid_row_rate:.0%} | {a0.exact_duplicate_rate_with_train:.0%} | {a0.exact_duplicate_rate_within_synthetic:.0%} |
| B | {b.mean_marginal_ks_class_feature:.6f} | {b.normalized_correlation_frobenius_gap:.6f} | {int(b.invalid_rows)}/1 200 | {b.hard_constraint_invalid_row_rate:.0%} | {b.exact_duplicate_rate_with_train:.0%} | {b.exact_duplicate_rate_within_synthetic:.0%} |

Une KS et un écart de corrélation plus faibles sont préférables. Sur cette exécution, B est moins proche du train qu'A0 sur ces deux métriques et ne réduit pas le taux de lignes invalides. Aucune classe n'a un taux de lignes invalides inférieur à 100 % dans A0 ou B :

| Classe | A0 invalide | B invalide |
|---|---:|---:|
{class_lines}

## Violations détaillées

Les occurrences ci-dessous sont des **hits de règles non exclusifs**; une ligne peut enfreindre plusieurs règles. Le contrôle `count ≤ paquets` reste un audit et n'est pas dans la loss de B.

| Famille | A0 | B | Écart B − A0 |
|---|---:|---:|---:|
{fam_lines}

La famille des égalités déterministes reste à 6 000 violations pour les cinq relations (1 200 par relation) dans chacun des modèles. Les pénalités ne sont donc pas encore suffisantes pour satisfaire exactement ces égalités. Les hits d'intégralité augmentent dans B malgré la pénalité périodique. Les violations négatives, de bornes et `count ≤ paquets` diminuent, mais sans faire passer une ligne synthétique sous le seuil d'invalidité.

## Journal B et interprétation

À l'époque 40 : loss adversariale G = {last.generator_adversarial:.4f}; loss totale G = {last.generator_total:.4f}; loss critic = {last.critic_loss:.4f}; gradient penalty = {last.gradient_penalty:.4f}. Les cinq losses de pénalité et les taux d'audit sont dans `model_b_training_history.csv`. Le mini-lot de suivi final restait à {last.invalid_row_rate:.0%} de lignes invalides.

Cette expérience vérifie que l'implémentation s'entraîne et produit des journaux, mais elle **ne valide pas encore l'efficacité de B**. L'écart entre pertes et le maintien des égalités exactes suggèrent de revoir la mise à l'échelle/pondération et l'imposition structurelle de variables dupliquées avant C. Une étude de sensibilité complète des poids n'a pas été réalisée : seul le candidat `{1.0}` par famille a été entraîné. Ces constats ne sont pas des preuves de cause; ils motivent le diagnostic suivant.

## Limites et sécurité des données

Les doublons exacts avec train sont à 0 % pour les deux générations; ce contrôle ne détecte pas les quasi-doublons ni les chevauchements de sessions. Le rapport de préparation indique que l'ordre temporel et la séparation de sessions n'ont pas pu être vérifiés, faute d'horodatages/provenance conservée. Le jeu de test n'a servi ni à l'entraînement, ni à la génération, ni à cette évaluation préliminaire.

## Conclusion de phase

Ne pas commencer C sur la base de cette exécution. Il faut d'abord diagnostiquer et améliorer B, puis refaire la comparaison A0/B avec le même validateur. Le code et les artefacts ici sont conservés comme première expérience B, pas comme modèle validé.
"""
    (ROOT / "reports/model_ab_preliminary_evaluation.md").write_text(report, encoding="utf-8")
    print("Rapport complété : reports/model_ab_preliminary_evaluation.md")


if __name__ == "__main__":
    main()
