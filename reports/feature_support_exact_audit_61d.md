# Audit exact des supports et distributions des 61 features

**Date : 19 décembre 2026 — périmètre train-only — aucune modification des données ou modèles**

## Résumé

L’audit a calculé les supports complets de `train_fit` (1 589 039 lignes) et a produit un contrôle descriptif séparé sur `train_monitor` (176 560 lignes). Les 61 variables possèdent un support de faible cardinalité (≤ 32 modalités dans cet audit) pour seulement six features : quatre indicateurs binaires, `Down/Up Ratio` (23 modalités) et `min_seg_size_forward` (26 valeurs observées, dont des valeurs négatives atypiques). Les autres 55 variables ont des supports de cardinalité supérieure, jusqu’à 1 103 735 valeurs distinctes.

Les 33 variables déclarées entières sont intégralement entières dans `train_fit` sous la tolérance native indiquée ci-dessous. Plusieurs variables déclarées continues sont aussi très souvent entières, ce qui confirme que le caractère entier observé ne suffit pas à déterminer la tête générative. Les variables Active/Idle et plusieurs minima ont des masses en zéro importantes. Les relations min/moyenne/max sont satisfaites sur les données auditées; les égalités min=moyenne ou moyenne=max sont fréquentes et varient selon la classe.

## Méthode et définition de « exact »

- Seuls `data/processed/model_b_v2/train_fit.csv` et `train_monitor.csv` ont été lus. `train_fit` constitue la source de référence pour les supports et fréquences; `train_monitor` sert uniquement de vérification descriptive. Aucun paramètre n’a été ajusté à partir de monitor.
- Les supports/cardinalités sont comptés exactement sur les valeurs `float64` enregistrées dans la représentation d’entraînement standardisée. L’affinité du scaler par feature est injective; la cardinalité ainsi comptée est le support exact observé dans les fichiers préparés. Les min/max, quantiles et moments sont inversés en unités natives avec les paramètres du scaler déjà sauvegardés. Le scaler n’a pas été réajusté.
- Pour rendre les fréquences de faible cardinalité lisibles, les modalités sont restituées en unités natives; les features déclarées entières sont affichées comme entiers afin d’absorber les résidus d’inversion de l’ordre de 10⁻¹⁰.
- Pourcentage entier : `|x - round(x)| ≤ 10⁻⁶` en unités natives. Pourcentage zéro et sentinelle -1 : comparaison après inversion, avec tolérance native 10⁻⁶. Les colonnes `negative_count` et `sentinel_minus1_count` restent séparées afin que le lecteur puisse isoler les sentinelles des autres négatifs.
- Quantiles exacts empiriques : q01, q05, q25, médiane, q75, q95 et q99, obtenus sur toutes les observations de la feature/groupe. `std` est l’écart-type d’échantillon (ddof=1).
- Les relations et égalités sont évaluées avec `atol=10⁻⁶`, `rtol=10⁻¹²` en unités natives afin d’ignorer uniquement les écarts numériques résiduels de l’inversion. Pour Flow IAT, `Flow IAT Min = -1` est recensé comme sentinelle; il est exclu du dénominateur des tests min=moyenne et de l’ordre min/moyenne. La comparaison moyenne=max reste active sur toutes les lignes. Aucun enregistrement n’est nettoyé ou modifié.

## Livrables produits

- [Synthèse exacte par feature et partition](../results/tables/feature_support_exact_61d.csv) — 122 lignes : 61 features × train_fit/train_monitor; cardinalité, statistiques, taux de zéros/entiers/négatifs/sentinelle et fréquences de chaque modalité lorsque la cardinalité ≤ 32.
- [Statistiques par classe](../results/tables/feature_support_by_class_61d.csv) — 1 464 lignes : 61 features × 12 classes × deux partitions, avec cardinalité et mêmes résumés. Les modalités de faible cardinalité contiennent leur fréquence par classe en JSON.
- [Statistiques des triplets](../results/tables/triplet_statistics_exact_61d.csv) — 192 lignes : huit triplets × 12 classes × deux partitions; taux d’égalité, compte des sentinelles, violations d’ordre et résumés empiriques des deux écarts dans des colonnes JSON.

Les modalités complètes sont fournies uniquement pour les features de cardinalité ≤ 32; énumérer plusieurs millions de modalités pour les autres serait redondant avec leurs cardinalités et les quantiles, et produirait des fichiers inutilement volumineux. La distribution des variables à support élevé est représentée par les statistiques descriptives complètes et ventilée par classe dans les CSV.

## Résultats train_fit

| Résumé | Valeur |
|---|---:|
| Features auditées | 61 |
| Lignes | 1 589 039 |
| Cardinalité minimale / médiane / maximale | 2 / 117 367 / 1 103 735 |
| Features de cardinalité ≤ 32 | 6 |
| Features de cardinalité ≤ 64 | 6 |
| Features déclarées entières avec 100 % de valeurs entières (tolérance 10⁻⁶) | 33 / 33 |
| Relations min/moyenne/max, ordres violés | 0 sur les huit triplets audités |
| Valeurs Flow IAT Min = -1 | 2 079 |

Les quatre features binaires de support exact `{0,1}` sont :

| Feature | 0 | 1 | Taux de zéro |
|---|---:|---:|---:|
| SYN Flag Count | 1 493 481 | 95 558 | 93,986 % |
| Fwd PSH Flags | 1 493 481 | 95 558 | 93,986 % |
| PSH Flag Count | 1 030 537 | 558 502 | 64,853 % |
| URG Flag Count | 1 475 470 | 113 569 | 92,853 % |

`Down/Up Ratio` prend 23 modalités en train_fit, de 0 à 156. Ses modalités dominantes sont 1 (896 253, 56,40 %), 0 (642 686, 40,44 %) et 2 (30 558, 1,92 %); les 20 autres modalités rassemblent les 19 109 observations restantes. La masse dominante et la longue queue plaident contre une tête catégorielle non ordonnée qui traiterait 0, 1, 2 et 156 comme équidistants.

`min_seg_size_forward` a également un support enregistré de 26 valeurs, mais son support contient des valeurs négatives atypiques extrêmes (-536 870 661, -536 870 660 et -83 885 313) ainsi que -1. La modalité zéro est observée 1 248 fois; les valeurs positives dominantes sont 20 (836 501) et 32 (633 385). Sa faible cardinalité ne justifie donc pas de la traiter comme une petite catégorie stable : la provenance des valeurs atypiques doit être résolue en premier.

La sélection des features à zéro au moins 50 % (seuil descriptif, pas décision de modèle) comprend : SYN Flag Count, Fwd PSH Flags, URG Flag Count, Active Std, Idle Std, Active Max/Mean/Min, Idle Max/Mean/Min, PSH Flag Count, Bwd IAT Std, Bwd Packet Length Std, Bwd Packet Length Min, Fwd Packet Length Std, Fwd IAT Std, Min Packet Length, Fwd Packet Length Min et Down/Up Ratio. Les proportions exactes sont dans le CSV de synthèse.

Les variables continues ont un comportement hétérogène : `Flow Packets/s` n’est entier que dans 4,157 % des lignes, mais `Idle Max`, `Idle Min`, `Active Max`, `Active Min`, `Flow IAT Max` et plusieurs durées déclarées continues sont entières à 100 %. Les moyennes, écarts-types, variances et débits gardent une fraction importante. Cette distinction reflète la formule d’export et la quantification native, pas nécessairement le type mathématique que doit produire le modèle.

## Validation descriptive sur train_monitor

Les cardinalités de monitor restent généralement dans le même ordre, avec les supports rares moins souvent observés : Down/Up Ratio compte 11 modalités, contre 23 dans fit; `min_seg_size_forward` en compte 17, contre 26; les quatre drapeaux restent binaires. Les fréquences des quatre indicateurs binaires restent proches de celles de fit. Monitor n’a servi ni à choisir la représentation, ni à régler les tolérances, ni à ajuster des paramètres.

Pour les triplets, les taux agrégés sont aussi proches entre partitions. Les taux de l’égalité simultanée des trois colonnes sur fit sont : Active 90,10 %, Idle 89,74 %, Bwd IAT 62,58 %, backward packet length 62,37 %, forward packet length 54,51 %, Fwd IAT 53,25 %, Flow IAT 31,49 % après exclusion de 2 079 sentinelles, et packet length global 19,63 %. Les taux monitor correspondants sont respectivement 90,20 %, 89,83 %, 62,60 %, 62,41 %, 54,49 %, 53,16 %, 31,53 % (229 sentinelles exclues du bas de relation) et 19,85 %.

L’égalité des trois valeurs est la conjonction des deux égalités adjacentes; ses taux et effectifs exacts par classe sont dans `triplet_statistics_exact_61d.csv`. Les distributions des écarts `moyenne - min` et `max - moyenne` sont résumées par min, q01, q05, q25, médiane, q75, q95, q99, max, moyenne et écart-type, dans les cellules JSON pour chaque classe et source. La dispersion des taux de zéro par classe est forte : par exemple, la part d’écarts nuls min→moyenne Active va de 66,21 % à 100 % sur les classes fit, et la part d’écarts nuls Idle de 48,80 % à 100 %. Les médianes de gaps varient également largement; l’IAT a des amplitudes allant de quelques unités à plusieurs dizaines de millions selon classe.

## Négatifs et sentinelles

Les valeurs n’ont pas été réparées. Les CSV indiquent, pour chaque feature et classe, `negative_count` et `sentinel_minus1_count`. Le décompte de négatifs atypiques peut être obtenu en distinguant les sentinelles -1 reconnues de toutes les autres valeurs négatives; `Flow IAT Min` demeure explicitement non résolu. Les sentinelles documentées des fenêtres initiales restent séparées. Les minima, quantiles et écarts conservent les atypies; aucune winsorisation, suppression ou recodification n’a été appliquée.

## Proposition de représentation par famille — non implémentée

| Famille empirique | Proposition à tester | Motif et risques à mesurer |
|---|---|---|
| Quatre flags `{0,1}` | Têtes Bernoulli/catégorielles conditionnées par la classe. | Support exact faible; contrôler la calibration et les fréquences par classe, surtout pour les classes rares. |
| `Down/Up Ratio` (23 modalités fit, 0–156, masse 0/1) | Tête ordinale/quantifiée ou distribution catégorielle ordonnée avec traitement explicite de la queue rare. | Une tête catégorielle simple perd l’ordre; la quantification uniforme peut sous-représenter la queue et produire des modalités non observées. |
| Autres compteurs et features déclarées entières à support élevé | Tête ordinale discrétisée adaptative ou quantification différentiable par familles d’échelle; comparer à une sortie continue avec pénalité d’intégralité. | Arrondi straight-through biaise le gradient; bins fixes peuvent déformer les queues et les dépendances. Support exact peut croître avec plus de données. |
| Variables continues à grande cardinalité | Sorties continues après transformation ajustée sur train_fit (asinh/log1p lorsque le domaine et les négatifs le permettent), inversion explicite. | Une transformation ne doit pas effacer les négatifs conservés ni écraser les queues. `Flow Packets/s` et rates demandent un traitement signé si négatifs maintenus. |
| Variables à masse de zéro élevée | Modèle en deux parties : probabilité d’être exactement zéro puis valeur conditionnelle non nulle; combiner avec tête continue ou entière selon le type. | L’indépendance entre présence et magnitude peut casser les corrélations; test par classe nécessaire. Les flags binaires n’ont pas besoin de cette construction séparée. |
| Sentinelles documentées / Flow IAT Min=-1 | État sentinelle séparé (indicateur + valeur conditionnelle), sans fusionner -1 avec les négatifs atypiques. | Pour Flow IAT Min, statut toujours non résolu; ne pas figer la branche avant confirmation sémantique. |
| Triplets ordonnés | Paramétrisation jointe du minimum et des deux gaps, chaque gap avec masse atomique en zéro et branche positive. | Garantit l’ordre, mais risque de déformer les marginales/jointures; les taux d’égalité varient par classe. Pour Flow IAT, traiter le sentinel à part. |
| `min_seg_size_forward` | Différer le choix de tête jusqu’à la résolution des valeurs négatives atypiques; conserver un type entier pour les valeurs régulières selon le schéma actuel. | La cardinalité faible est influencée par plusieurs valeurs négatives extrêmes; une tête catégorielle les apprendrait comme modalités normales. |

### Ordre de validation recommandé

1. Documenter la provenance des négatifs atypiques et confirmer la sémantique des sentinelles, sans modifier les lignes.
2. Tester séparément (a) sorties continues transformées, (b) flags catégoriels, (c) quantification ordinale des compteurs, puis (d) décomposition zéro/valeur et (e) gaps ordonnés à atome nul.
3. Pour chaque variante, comparer supports, fréquences par classe, quantiles, corrélations, égalités des triplets, diversité, duplicats et stabilité des gradients sur les données autorisées. Garder `train_monitor` en validation descriptive et préserver le test final indépendant.
4. Ne faire entrer une modification dans A/B/C qu’après validation de ces analyses et protocole, puis seulement avec autorisation d’implémentation/entraînement.

## Traçabilité et limites

L’audit est descriptif. Il ne modifie ni données, ni règles, ni code modèle, ni checkpoints; il ne lance aucun entraînement ni génération et ne lit pas `test.csv`. La cardinalité est exacte pour les valeurs stockées dans les deux fichiers préparés en float64; elle ne prétend pas identifier une modalité sémantiquement nouvelle si deux valeurs de source étaient déjà confondues par un prétraitement antérieur. Les modalités complètes des supports élevés ne sont pas énumérées; la cardinalité exacte et leurs statistiques par classe sont livrées.

**Recommandation :** conserver une représentation mixte plutôt que traiter les 61 dimensions uniformément : flags catégoriels, features continues avec transformations adaptées et gestion de zéros, variables entières à haute cardinalité par têtes ordinales/quantifiées, sentinelles à état séparé, et triplets générés conjointement avec gaps admettant zéro. Commencer par lever l’incertitude sur les négatifs et valider les petites ablations sur les seules partitions train autorisées. Aucune de ces propositions n’a été implémentée.
