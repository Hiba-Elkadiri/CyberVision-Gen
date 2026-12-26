# Génération diagnostique et validation stricte A v5

## Exécution effective

Chargement `weights_only=True` du checkpoint existant A v5, puis génération en `eval()` et `torch.no_grad()` avec seed 20261221 (seed d'entraînement 95119). 12 labels du checkpoint, cinq lignes chacune, 61 features dans l'ordre du checkpoint : 60 échantillons. Les contrôles d'export ont confirmé dimensions, association des labels, valeurs finies, flags binaires et ordre natif des sept triplets E5. Aucun optimizer, changement de poids, clipping, réparation, train_monitor ou test.csv. Le seul accès train_fit de cette opération est la lecture chunkée pour le contrôle de doublons exacts; références de min/médiane/max venant de l'audit descriptif existant.

Checkpoint SHA-256 vérifié avant/après génération : `deb25c145f8f3dc0e276910333d9dee4874f5312289737e3a71652dcdeaed4d6` (inchangé). RAM : 2,547 Gio avant, 2,563 Gio après. Temps de la commande génération + validation + scan doublons : 20,257 s.

## Validateur v2.2 strict

| Mesure | Résultat |
|---|---:|
| Lignes valides | 0/60 (0 %) |
| Lignes invalides | 60/60 (100 %) |
| Non finis | 0 |
| Violations d'intégralité | 0 |
| Violations flags binaires | 0 |
| Violations non-négativité | 529 |
| Flow IAT Min non-négativité, sentinelle non résolue | 8 |
| Ordre triplets | 60 |
| Bornes simples | 1 |
| Bornes avec sentinelle | 0 |
| Moniteurs de relations empiriques (non durs) | 223 |
| Audit compteurs (non dur) | 0 |
| Doublons exacts internes | 0 |
| Doublons exacts avec train_fit | 0 |

La violation d'ordre restante est le triplet **Flow IAT**, exclu intentionnellement d'E5 et non réparé. Les sept triplets E5 sont vérifiés ordonnés pendant l'export. Les moniteurs empiriques restent descriptifs et ne contribuent pas au taux strict d'invalidité. Le total 537 de non-négativité inclut la famille Flow IAT Min non résolue (529 + 8).

Les violations non négatives touchent plusieurs features, notamment Flow IAT Mean (60), Bwd Packets/s (60), Packet Length Variance (60), Subflow Bwd Bytes (60), Bwd Header Length (53), Fwd Header Length (26), Flow Bytes/s (23), Fwd IAT Total (21) et Total Length of Bwd Packets (15). Un seul échantillon viole la borne Destination Port. Les détails par règle/feature et les comptes par classe sont enregistrés dans les CSV du dossier expérimental.

## Comparaison descriptive A v3/v4/v5

Les trois sorties contiennent 60 lignes, 5 par classe, et sont évaluées ici avec le même validateur v2.2. v3/v4 ne sont pas régénérés. Les comptages incluent la règle `nonnegative_unresolved_sentinel` dans la colonne non-négativité élargie; les règles souples sont séparées.

| Version | Lignes invalides | Entiers | Non-négativité + Flow IAT Min | Ordre | Bornes | Non finis | Binaire | Moniteurs empiriques |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A v3 | 60/60 | 1 560 | 1 391 | 329 | 96 | 0 | 0 | 240 |
| A v4 | 60/60 | 0 | 451 | 268 | 2 | 0 | 0 | 177 |
| A v5 | 60/60 | 0 | 537 | 60 | 1 | 0 | 0 | 223 |

Les résultats indiquent une réduction importante des inversions de triplets v5 par rapport à v3/v4, mais les 60 écarts résiduels correspondent à Flow IAT, hors E5. Les non-négatifs restent plus nombreux qu'en v4; la violation de signe est un problème indépendant d'E5. Chaque ligne demeure invalide. Aucun résultat ne démontre une performance statistique ou applicative. Les distributions min/médiane/max et excursions de support (descriptives, non contraintes dures) sont dans `distribution_ranges_trainfit_descriptive.csv`.

## Artefacts

Sous `results/experiments/hybrid_v5_a_diagnostic/` : `a_v5_native_features.csv`, `a_v5_native_with_labels.csv`, `validator_details.csv`, `validation_by_class.csv`, `validation_by_class_and_rule.csv`, `validation_by_rule.csv`, `distribution_ranges_trainfit_descriptive.csv`, `duplicates.json`, `metadata.json`, `execution.log`, `comparison_v3_v4_v5.csv`.

## Décision

**PARTIAL GO pour poursuivre des expériences de représentation A seulement**, puisque E5 améliore l'ordre de ses sept groupes mais le taux strict reste 0 % valide. A v5 n'est pas déclaré performant; clarifier les contraintes non négatives/Flow IAT et augmenter les tailles d'échantillon avant toute conclusion. Ne pas démarrer B/C sur ce seul smoke.
