# Diagnostic ciblé des sorties A v4

## Méthode et label

Les comptages ci-dessous ont été recalculés à partir de `data/synthetic/hybrid_v4_a_smoke_20261219/a_native.csv` avec le validateur v2.2 inchangé. Les fréquences négatives de référence et les états E5 sont calculés en lecture par blocs de `train_fit.csv`, après inversion du scaler train-only. Aucun autre split n'a été utilisé.

Le label rencontré est littéralement `Web Attack � Brute Force` et son frère `Web Attack � XSS`. La chaîne contient U+FFFD (octets UTF-8 `EF BF BD`), un caractère de remplacement déjà présent dans le CSV préparé. Ce n'est pas une erreur d'affichage résolue par devinette : aucune lettre d'origine ne peut être récupérée à partir de U+FFFD. Les chaînes exactes sont conservées; l'identifiant canonique est un mapping distinct `class_00`…`class_11`. Voir `results/tables/class_label_encoding_map_v4.json`.

## Règles du validateur

Sur 60 échantillons, les règles globales (un seul comptage, sans dupliquer les lignes par classe) donnent :

| Famille | Violations | Qualification |
|---|---:|---|
| Non-négativité | 391 | Contradictoire pour les variables ayant des négatifs train_fit; pour les autres c'est une propriété de données candidate, pas une loi démontrée. |
| Flow IAT Min sentinelle/non-négativité | 60 | Sentinelle non résolue; ne peut pas être déclarée satisfaite. |
| Ordre triplets | 268 | Règle structurelle justifiée pour les sept triplets E5; Flow IAT est à part et reste sémantiquement incertain avec ses négatifs. |
| Entiers | 0 | Conforme aux variables entières déclarées. |
| Bornes simples | 0 | Aucune violation dans ce lot. |
| Bornes avec sentinelle | 2 | Init_Win_bytes_forward; statut de -1 non résolu, la borne ne peut pas être interprétée comme universelle sans sa convention. |
| Compteur directionnel | 12 | Fwd PSH Flags <= Total Fwd Packets. Relation sémantiquement plausible; observations de smoke insuffisantes pour expliquer l'écart. |
| Relations empiriques | 177 | Moniteurs seulement, non durs : Subflow Bwd Packets/Total Backward Packets 60; Subflow Bwd Bytes/Total Length Bwd 58; Subflow Fwd Bytes/Total Length Fwd 35; Subflow Fwd Packets/Total Fwd Packets 24. |

Les règles empiriques ne rendent pas une ligne invalide et ne doivent pas être promues en contraintes dures sur la base de ce résultat. Tous les 60 échantillons restent invalides selon le validateur strict, car chacun a des violations dures. Le tableau détaillé par classe/règle est `results/tables/a_v4_rule_violations_by_class.csv`.

## Sept règles de non-négativité contestées

Les comptes générés sont recalculés dans `results/tables/a_v4_negative_feature_class_generated.csv`. Les proportions et quantiles négatifs train_fit sont séparés par classe dans `results/tables/train_fit_negative_quantiles_by_feature_class.csv`. Ils montrent que les sorties négatives v4 sont fréquentes (de 37 à 60 sur 60 selon la feature) alors que le taux train_fit varie fortement par feature et par classe. Une présence rare ou concentrée dans certaines classes ne justifie pas des sorties négatives quasi systématiques. Les minima/maxima et quantiles générés vs train_fit par classe sont dans `results/tables/a_v4_feature_support_by_class.csv`.

Ces variables sont contradictoires ou indéterminées, pas « légitimes » par défaut : Flow IAT Max/Mean et Flow Packets/s/Bytes/s sont en outre liées au problème documenté des durées négatives; les longueurs d'en-tête peuvent comporter des anomalies; Fwd IAT Min et min_seg_size_forward nécessitent provenance et sémantique supplémentaires. Le validateur n'a pas été changé.

## Ordre par triplet

Les 268 violations d'ordre sont détaillées par feature/règle et classe dans `results/tables/a_v4_rule_violations_by_class.csv` et `results/tables/hybrid_v3_vs_v4_a_triplet_comparison.csv`. Flow IAT est inclus par le schéma historique, mais exclu du prototype E5; E5 ne doit pas être invoqué pour justifier ou masquer son échec.

## E1, valeurs extrêmes et limites

E1 est une bijection signée asinh; ses tests round-trip couvrent des extrêmes train_fit et les calculs float64. Une inversion numérique E1 ne peut expliquer les violations systématiques de signe : v4 encode les native values par `asinh` et reconstruit par son inverse, puis le validateur compare les CSV natifs. L'erreur d'inversion doit toutefois être tolérée numériquement (ordre de grandeur float64), pas confondue avec une réparation. Les valeurs générées hors min/max train_fit sont des excursions descriptives, non des impossibilités démontrées. Les extrêmes générés et références sont exportés par feature/classe dans la table ci-dessus.

La table classe/règle est exhaustive pour les règles signalées par le validateur; les CSV feature/class permettent de distinguer les négatifs et les excursions. Les fréquences d'égalité des triplets à seulement cinq lignes par classe sont trop bruitées pour mesurer la fidélité des égalités.
