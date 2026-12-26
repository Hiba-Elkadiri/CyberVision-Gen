# A v5 — précontrôle smoke, exécution bloquée

## Résultat

Aucun entraînement ni aucune génération n'a été exécuté. Le point d'entrée `src/training/train_hybrid_v5.py` est explicitement un stub : même si la configuration était activée, il refuse le training runner après le contrôle. La configuration présente `experiment_status: technical_validation_only` et `training_enabled: false`. Il n'existe pas de module de génération/checkpoint v5 prêt à charger. Cette mission demandait de s'arrêter si un problème bloque l'exécution; aucun garde-fou n'a été contourné.

## Précontrôles effectués

- `V5_INTEGRATION_AUDIT.md` : lu; statut PARTIAL GO pour smoke technique.
- `V5_TRAINING_READINESS.md` : lu; il décrit encore l'ancien état NO-GO avant relance réussie des tests. La commande ciblée a depuis réussi (3 tests dans l'audit précédent), mais ce rapport n'avait pas été révisé.
- Configuration v5 : inspectée; run interdit par paramètres actuels.
- Runner : inspecté; stub sans entraînement.
- GPU : absent; PyTorch 2.10.0+cpu. Thread limité à 1 pour le contrôle.
- RAM disponible au contrôle : 2,04 Gio.
- Dossiers de sortie dédiés `models/experiments/hybrid_v5_a_smoke/` et `data/synthetic/hybrid_v5_a_smoke_20261219/` absents avant l'opération.
- Checkpoints v3/v4 non chargés ni modifiés. `test.csv` et `train_monitor` non lus.

## Mesures expérimentales

Aucune mise à jour, aucun checkpoint et aucun échantillon v5. Les indicateurs de validité et de qualité sont donc **non mesurés**. Il n'y a pas de comparaison expérimentale A v4/v5 à rapporter.

## Décision

**NO-GO pour l'exécution dans cette mission** tant qu'un runner d'entraînement/génération versionné et une configuration de smoke explicitement limitée à 40 updates maximum ne sont pas implémentés et audités. Le présent rapport ne conclut rien sur la qualité de l'architecture v5.
