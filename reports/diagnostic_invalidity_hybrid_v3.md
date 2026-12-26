# Diagnostic des générations invalides — hybrid v3

## Périmètre et méthode

Diagnostic en lecture seule des CSV de générations A/B/C du smoke v3 (60 lignes par modèle, 5 par classe), du validateur `plausibility_constraints_v2_2_proposed.json` et des audits descriptifs déjà produits à partir de `train_fit`. Aucun CSV réel n'a été ouvert pendant ce diagnostic. `test.csv` n'a pas été lu. Le run v3 avait seulement deux mises à jour du générateur par modèle : ce résultat décrit les sorties du smoke et ne permet pas de conclure à la convergence.

## Résultat par modèle

| Modèle | Lignes invalides | Valeurs non finies | Violations entier | Non-négativité stricte | Ordre min/moy/max | Violations de bornes |
|---|---:|---:|---:|---:|---:|---:|
| A | 60/60 (100 %) | 0 | 1 560 | 1 358 | 329 | 6 |
| B | 60/60 (100 %) | 0 | 1 560 | 1 376 | 332 | 9 |
| C | 60/60 (100 %) | 0 | 1 560 | 1 363 | 324 | 6 |

Le tableau consolidé des règles, classes et variables est dans `results/tables/hybrid_v3_smoke_feature_diagnostic.csv`, `hybrid_v3_smoke_feature_by_class_diagnostic.csv` et `hybrid_v3_smoke_triplet_diagnostic.csv`.

Les trois modèles ont donc le même défaut structurel dominant : chaque ligne enfreint au moins une règle dure. Pour A, les plus fréquentes sont les variables entières produites en continu, puis les règles non négatives et les triplets. Les flags binaires n'ont aucune violation et aucune valeur n'est non finie.

## Causes et statut des preuves

| Cause | Constat | Statut |
|---|---|---|
| Variables entières émises en continu | Le générateur v3 a une tête continue pour les 57 variables non binaires ; 1 560 violations cumulées sur les 60 lignes A dans le validateur. | Cause directe confirmée dans l'architecture et les sorties. |
| Non-négativité trop générale | L'audit `train_fit` contient des valeurs négatives pour `Flow Duration`, `Flow IAT Max/Mean`, `Flow Packets/s`, `Flow Bytes/s`, `Fwd/Bwd Header Length`, `Fwd IAT Min` et `min_seg_size_forward`. Le validateur impose néanmoins des règles non négatives à ces variables. | Incompatibilité données/règle confirmée ; origine et légitimité des négatifs non confirmées. |
| Générateur peu entraîné | A/B/C v3 n'ont reçu que 2 mises à jour générateur. | Limite confirmée ; insuffisant pour conclure sur l'apprentissage. |
| Triplets min/moyenne/max | Les sorties sont indépendantes par variable ; pour A, 329 lignes ont au moins une violation d'ordre dans les contrôles agrégés du validateur. Les diagnostics par triplet montrent que Flow IAT et les longueurs de paquets sont particulièrement concernés. | Cause structurelle confirmée ; l'effet d'un entraînement plus long n'est pas établi. |
| Bornes déclarées | Des sorties franchissent quelques bornes du schéma, notamment des ports. | Violation observée ; la cause n'est pas uniquement l'entraînement et les bornes ne sont pas toutes sémantiquement confirmées. |
| E1/E2 | La transformation E1 avait passé les tests de round-trip sur les supports contrôlés. Les quatre flags E2 sont exactement binaires en sortie. | Aucun défaut observé dans ces deux composants pour expliquer l'invalidité dominante. |
| GP en espace mixte | Le gradient penalty interpole les flags binaires entre 0 et 1 et les sorties continues/discrètes hors support. | Limite méthodologique ; pas la cause directe des violations du CSV final. |

L'« extérieur aux min/max de train_fit » est uniquement un moniteur descriptif : il ne prouve pas qu'une observation générée est impossible. Les valeurs négatives ne sont pas qualifiées d'erreurs ou de sentinelles par ce rapport.

## Corrections envisageables

1. Représenter les variables entières dans la passe avant du générateur avec un quantificateur straight-through, puis suivre aussi les valeurs inédites et les fréquences de support.
2. Appliquer une sortie non négative uniquement aux variables dont l'absence de négatifs est établie sur `train_fit`. Garder les variables à négatifs observés signées jusqu'à résolution de leur provenance ; ne pas les clipper.
3. Tester une paramétrisation conjointe des triplets qui encode les cas d'égalité et l'ordre, plutôt que trier ou réparer les échantillons après génération. Flow IAT reste à part tant que la valeur -1 n'est pas comprise.
4. Réexaminer séparément les bornes du schéma et le gradient penalty sur représentation mixte avant d'étendre les changements à B/C.

Ces choix doivent être validés par des ablations et des distributions par classe. Ils ne justifient pas de présenter les sorties actuelles comme plausibles.

## Artefacts chiffrés

- `results/tables/hybrid_v3_smoke_feature_diagnostic.csv`
- `results/tables/hybrid_v3_smoke_feature_by_class_diagnostic.csv`
- `results/tables/hybrid_v3_smoke_triplet_diagnostic.csv`
- `results/tables/hybrid_v3_smoke_invalidity_diagnostic_summary.json`

Les CSV détaillent les features, classes, écarts à l'entier, valeurs négatives, règles et violations de triplets.
