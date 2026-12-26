# Journal des expériences — CyberVision Gen

Toutes les dates sont locales au projet (Africa/Casablanca). `test.csv` n’a pas été ouvert durant les opérations ci-dessous.

| Date | Identifiant | Action | Données / protocole | Résultat | Statut |
|---|---|---|---|---|---|
| 2026-12-19 | HYBRID-E1/E2/E5-UNIT | Tests prototypes de représentations | Tests numériques, fixtures, petit échantillon train_fit et tables d’audit | 20 passés avant extensions; E1 signe/round-trip, E2 modalités, E5 états/ordre/gradients | Vérification locale |
| 2026-12-19 | HYBRID-V3-TESTS | Tests intégration + régressions | `pytest src/models src/evaluation tests/representations tests/models -q` | 63 tests + 9 sous-tests réussis | Vérification logicielle |
| 2026-12-19 | HYBRID-V3-SMOKE | A/B/C conditionnels, depuis zéro | train_fit seul; échantillon uniforme de 50 000 pour échelles E1; réservoir max 256/classe; batch 8; 2 steps/modèle; 1 critic; CPU | A/B/C terminés; losses/gradients finis; aucune conclusion de convergence | Pilote exploratoire |
| 2026-12-19 | HYBRID-V3-SAMPLES | Génération exemple | 5 lignes/classe × 12 classes × 3 modèles | 60 lignes/modèle, matrices 8×8 et tables sauvegardées | Smoke seulement |
| 2026-12-19 | HYBRID-V3-VALIDATION | Validation centralisée | Schéma v2.2; scan exact par hash puis comparaison ligne entière contre train_fit; références monitor depuis table descriptive | A/B/C : 60/60 lignes invalides; 0 non-fini; 0 flag invalide; 0 doublon exact interne ou train_fit | Échec de plausibilité attendu au stade smoke |
| 2026-12-19 | HYBRID-V3-VIZ | Matrices d’exemples | Une ligne train_monitor/classe et une générée/classe/modèle; E1-space, masque explicite | 48 matrices dans la figure/table; 61 cellules actives + 3 padding | Visualisation descriptive |

## Fichiers d’expérience

- Config smoke : `configs/model_hybrid_v3_smoke.yaml`.
- Historique et échelles : `results/tables/hybrid_v3_smoke_history.json`.
- Checkpoints : `models/experiments/hybrid_v3_smoke/{a,b,c}_hybrid_v3_smoke.pt`.
- Tables de validation : `results/tables/hybrid_v3_smoke_validation_summary.json`, `hybrid_v3_smoke_violations_by_class.csv`, `hybrid_v3_smoke_binary_by_class.csv`, `hybrid_v3_smoke_distribution_by_class.csv`.
- Sorties brutes générées : `data/synthetic/hybrid_v3_smoke_20261219/`.
- Exemples de matrices : `results/examples/hybrid_v3_smoke_20261219/`.
- Figure : `results/figures/hybrid_v3_smoke_8x8_examples.png`.

Le pipeline historique et ses artefacts ne sont pas remplacés. Les mesures de ce journal ne sont pas des résultats définitifs.

## Finalisation — 25-26 décembre 2026

| Identifiant | Action | Statut |
|---|---|---|
| pilote_A_quantile, pilote_A_log, pilote_B_quantile | 800 itérations, choix de la représentation | conservés |
| A_mlp_s1, B_mlp_pw02_s1, C_mlp_s1 | 5 000 itérations, taux 2e-4 | conservés, intermédiaires |
| A_cnn_s1 | CNN large, 5 000 itérations prévues | interrompu (plus de 1,2 s/itération), aucun résultat |
| abl_mlp, abl_cnn | 1 500 itérations, ablation | terminés |
| A_final, B_final, C_final | 12 000 itérations, taux 4e-4 | modèles retenus |
| Aval | 36 classifieurs, gel, test lu une fois | terminé |
