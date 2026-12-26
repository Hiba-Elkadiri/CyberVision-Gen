# Audit approfondi du modèle B — diagnostic des pénalités et des performances

**Périmètre.** Analyse en lecture seule des journaux historiques, checkpoints, métadonnées et sorties synthétiques A0/B déjà présents. Le test n’a pas été lu; aucun entraînement, réparation de lignes ou modification de checkpoint n’a été effectué. Les rapports utilisent les évaluations train-only préexistantes.

## Résumé

B a réduit les violations négatives (28 090→15 173) et les bornes (1 078→238); il augmente les violations d’intégralité (34 656→40 463). Malgré ces gains partiels, **100 % de lignes restent invalides** (1 200/1 200). La moyenne KS marginale se dégrade de 0.499 à 0.751; l’écart de corrélation normalisé augmente de 1.443 à 2.383. Les égalités déterministes violent toujours toutes les lignes: 1 200 hits par relation sur 1 200.

**Décision : option 1 — B nécessite des corrections avant toute comparaison supplémentaire.** Ne pas démarrer C sur cette version. Le défaut le plus probant est l’intégralité non normalisée: son gradient paramétrique mesuré est ≈1,20 million de fois l’adversarial au checkpoint final. Les égalités contribuent également 92,1 % de la somme scalaire des pénalités et ont un gradient ≈405 fois adversarial sur le lot diagnostique. Le KS se dégrade dans les 12 classes; la plus forte hausse est DoS Hulk (+0,350) et la plus faible PortScan (+0,180). Le déséquilibre ne suffit donc pas à expliquer l’échec global. Le modèle C pourra ensuite étudier le conditionnement renforcé des classes rares après correction de B, en mesurant les résultats classe par classe.

## 1. Relations déterministes

La somme observée de 6 000 n’est pas une agrégation ambiguë : chaque relation a 1 200 violations sur 1 200 exemples pour A0 et B, soit 100 % chacune (5 × 1 200). Sur l’échantillon réel de référence, les cinq relations sont exactes à la tolérance du validateur; les moyennes des écarts absolus sont au plus 2,4×10⁻¹⁴. Les valeurs moyennes et écarts-types de chaque côté de chaque relation figurent aussi dans le CSV dédié.

La règle est implémentée dans `constraint_validator.py` comme écart absolu supérieur à `1e-6 + 1e-9 × max(1, |x|, |y|)`. Les cinq paires sont chargées par `PlausibilityPenalty` depuis le schéma et ajoutées au total du générateur dans `train_model_b.py` avec poids 1.0. Le validateur et la loss B ont donc bien ces relations actives; il ne s’agit pas d’une omission d’appel.

Les relations se lisent ainsi: (1) `Fwd Header Length.1 = Fwd Header Length` (copie observée, sans formule métier indépendante); (2) `Avg Fwd Segment Size = Σ(longueurs des paquets Fwd) / nombre de paquets Fwd = Fwd Packet Length Mean`; (3) `Subflow Fwd Packets = Total Fwd Packets` dans le train observé, mais CICFlowMeter calcule un nombre moyen par sous-flux (`taille / sfCount`); (4) même réserve côté Bwd pour `Subflow Bwd Packets = Total Backward Packets`; (5) `Avg Bwd Segment Size = Σ(longueurs des paquets Bwd) / nombre de paquets Bwd = Bwd Packet Length Mean`. Le validateur traite chacune comme égalité absolue avec tolérance mixte; le module de pénalités somme le carré de la différence divisée par la plus grande échelle robuste des deux variables.

La relation des moyennes de taille de segment est justifiée par la définition du CICFlowMeter: moyenne = somme des longueurs divisée par le nombre de paquets. L’égalité `Fwd Header Length.1 = Fwd Header Length` est observée dans le train préparé, mais `.1` suggère un suffixe introduit à l’import pour distinguer des noms dupliqués: vérifier le CSV source avant de traiter cette redondance de schéma comme une loi de domaine. Les champs de compteurs de sous-flux sont par définition dépendants du nombre de sous-flux (`size()/sfCount` dans le code); l’égalité au nombre total est observée dans le train, mais pas garantie universellement si `sfCount` varie. Elle doit rester confirmée avant d’en faire une égalité dure. Les relations d’octets subflow, elles, ne sont pas des contraintes dures selon le schéma et ne sont pas incluses dans les cinq égalités.




## 2. Loss et équilibre des pénalités

La loss d’égalités est dominante dans les journaux: moyenne 167.86 par époque, contre 13.82 pour la non-négativité, 0.466 pour l’intégralité, 0.0031 pour les bornes et 0.022 pour min/moy/max. Sur les contributions cumulées des 40 époques, sa part est 92.1 %. La loss totale G moyenne est 180.82; la loss adversariale moyenne est -1.35. Cela indique une forte domination numérique, sans démontrer à elle seule la domination des gradients: les normes de gradient par composante n’ont pas été enregistrées.

La pénalité d’intégralité reste proche de 0.466 sur les 40 époques, tandis que le validateur mesure presque 99.2 % de violations cellule-variable. Le taux d’invalidité d’époque est resté à 100 %. Voir le CSV de contributions et les figures.

## 3. Intégralité par variable et classe

Le validateur compte 34 variables entières. Le total B est 40 463/40 800 cellules (99,17 %), contre 34 656/40 800 pour A0. Les augmentations A0→B les plus marquées sont `Flow Duration` (+1 167 cellules), `Bwd IAT Total` (+1 135), `Fwd IAT Total` (+1 125), `Fwd IAT Max` (+931) et `Bwd IAT Max` (+587). Dans B, ces variables atteignent respectivement 100 %, 96,2 %, 100 %, 85,3 % et 50,7 % de non-intégralité. Les valeurs par variable, distances moyennes/maximales au plus proche entier et taux par classe sont détaillés dans les deux CSV d’intégralité. `Destination Port` est à la fois entière et bornée à [0, 65535]. Les champs SYN/PSH/URG sont des compteurs d’occurrences, pas des booléens; aucun champ booléen strict n’est sélectionné. `Down/Up Ratio` reste une définition entière provisoire inscrite dans le schéma, à confirmer.

Le code dénormalise d’abord les sorties standardisées en unités originales (`float64`) avant calcul; l’inversion du scaler n’est donc pas appliquée deux fois dans le chemin normal. En revanche, l’intégralité est calculée comme `sin(π × fractional_part(x))²` directement en unités originales, sans division par l’échelle robuste. Cela contredit l’intention annoncée de normaliser les pénalités par feature. La dérivée par rapport à la sortie standardisée est multipliée par le facteur `scaler_scale` et peut exploser pour des compteurs à grande échelle. Le taux de violation utilise la tolérance relative/absolue du validateur; les colonnes d’écart à l’entier sont calculées à partir des sorties brutes sans arrondi correctif.



## 4. Marginales et corrélations

Le KS moyen se détériore pour 63 des 64 variables; seule `Flow Bytes/s` s’améliore légèrement (−0,0174). Les plus fortes hausses sont `Fwd IAT Max` (+0,657), `Max Packet Length` (+0,521), `Total Length of Fwd Packets` (+0,508), `Total Fwd Packets` (+0,464) et `Subflow Fwd Packets` (+0,446). Il n’y a donc pas dix améliorations KS à l’échelle des variables; le CSV liste les plus faibles écarts restants. Les différences entre classes restent disponibles dans la table KS par classe.

Les plus grands accroissements d’erreur de corrélation incluent `Fwd IAT Max`–`Fwd IAT Total` (+1,247 en erreur absolue de corrélation), `Fwd IAT Total`–`Bwd IAT Total` (+1,143) et `Flow Duration`–`Fwd IAT Total` (+1,141). Les tables contiennent toutes les paires de variables et les statistiques marginales train/A0/B en unités CICFlowMeter originales (moyenne, écart-type, min/max, quantiles, négatifs et non-entiers). Par exemple, `Fwd Header Length` a une moyenne de 254 dans l’échantillon réel train contre 4,57 millions dans B; B contient 31,25 % de valeurs négatives pour cette variable. `Flow Duration` est négatif dans 13,75 % de B. Aucun feature n’est constant dans B, mais plusieurs ont une dispersion très éloignée du train. Les métriques A0/B préexistantes emploient le même échantillon train par classe, les mêmes 64 variables, le même inverse scaler, 100 exemples par classe et les mêmes fonctions de calcul.



## 5. Contributions de loss et gradients

Les 40 époques sont finies dans les journaux. `G_total` baisse de 715,82 à 77,50 en extrêmes début/fin, mais oscille (37,91–715,82) et l’invalidité reste exactement à 100 % chaque époque. La loss critique moyenne est −8,98 (min −9,64, max −1,45); le Wasserstein moyen est −10,87; le gradient penalty moyen est 0,189 (0,150–0,200), sans signe de divergence numérique dans les valeurs enregistrées. La contribution moyenne pondérée des égalités est 167,86, environ 92,1 % de la somme des pénalités; l’adversarial moyen est −1,35. Les poids effectifs journalisés sont égaux aux poids configurés, 1.0 chacun.

Les normes de gradient par famille n’ont pas été enregistrées pendant l’entraînement, donc leur évolution historique ne peut pas être reconstituée. Une mesure rétrospective en inférence/autograd sur un lot déterministe à partir du checkpoint B final donne toutefois: gradient L2 sur les paramètres G de 7,98 pour l’adversarial, 9,55×10⁶ pour l’intégralité (≈1,20×10⁶ fois l’adversarial), 3,23×10³ pour les égalités (≈405 fois), 568 pour non-négativité, 0,817 pour min/moy/max et 0,154 pour bornes. Ces gradients sont finis et non nuls sur ce lot, mais l’intégralité et les égalités dominent massivement. C’est un diagnostic ponctuel du checkpoint final, pas une mesure de chacune des époques. Voir `model_b_checkpoint_gradient_diagnostic.csv`.

Cela indique une erreur de normalisation dans la pénalité entière et une forte domination mesurée des gradients par quelques familles. Les valeurs scalairement modestes de cette pénalité (≈0,466) ne révèlent pas ce problème car la dérivation traverse l’inverse scaler avec de grandes échelles. Les losses critiques et G sont enregistrées par époque, mais pas les normes de gradients ni le nombre de violations par famille historique pour chaque époque; les logs de violations sont un audit de dernier lot, pas une moyenne d’époque.

## 6. Sentinelle Flow IAT Min = −1

Le train préparé contient 2 308 occurrences recensées dans `flow_iat_min_sentinel_counts_full_train.csv`; le statut de cette valeur reste non résolu. Les sorties A0 et B n’en contiennent aucune sur leurs 1 200 lignes respectives; les comptages par classe sont dans `model_b_sentinel_diagnostic.csv`. Le code du validateur masque la sentinelle à la non-négativité et à la comparaison `Flow IAT Min ≤ Flow IAT Mean` seulement; `Flow IAT Mean ≤ Flow IAT Max` et les autres contraintes restent actives sur la ligne. Aucune réparation ou suppression n’a eu lieu.

## 7. Fidélité expérimentale

La réinférence en mémoire depuis le checkpoint final B, avec les labels ordonnés et seed 1234, reproduit le CSV standardisé à une différence maximale de 1,17×10⁻⁷, compatible avec la sérialisation CSV. Les deux configurations documentent le train préparé, le même scaler, les 64 features, les 12 classes dans le même ordre, le cap 5 000 et seed d’entraînement 42; A0 et B ont chacun 100 exemples par classe. `test.csv` n’a pas été ouvert. A0 checkpoint SHA-256 observé: `4a10e992f7003bb829426bfd64f3ef6a09add3cbc98fcd45f626428e67851dd0`; il concorde avec l’empreinte enregistrée antérieurement. B a été entraîné pendant 40 époques avec seed 42 selon sa configuration; la génération a produit 100 exemples × 12 classes, seed 1234, métadonnées `test_read=false`. Le checkpoint B a une empreinte calculée dans le tableau mais aucune empreinte de référence indépendante n’était disponible pour comparaison. Les contrôles détaillés sont dans `model_b_experimental_fidelity.csv`; la réinférence a été calculée uniquement en mémoire, sans réécrire les échantillons.

## 8. Problèmes, causes plausibles et corrections proposées

- **Égalités dominantes et toujours violées:** les gradients sont au contraire très élevés au checkpoint final. Vérifier d’abord l’optimisation/paramétrisation et la plausibilité des relations; requalifier les compteurs Subflow en moniteurs si leur définition le justifie, et traiter `.1` comme une possible redondance d’import.
- **Intégralité quasi inchangée:** la formule est périodique et surtout calculée sans échelle par feature. La dérivée traverse directement le facteur d’inverse scaler; normaliser l’écart aux entiers avec une échelle adaptée et vérifier les gradients sur des cas unitaires avant tout nouvel entraînement. Éviter l’arrondi automatique des sorties.
- **Validité globale nulle:** l’union des contraintes produit des échecs persistants. Évaluer les intersections de violations par ligne et prioriser les familles responsables au lieu de se fier aux sommes seules.
- **Qualité distributionnelle dégradée:** conduire une étude de sensibilité sur les poids, avec graines et budget contrôlés, après correction de la définition des contraintes.

## Conditions avant B révisé

1. Requalifier les cinq relations à partir des définitions CICFlowMeter et du schéma CSV; en particulier les compteurs subflow et le suffixe `.1`.
2. Instrumenter des normes de gradients par famille, ainsi que les gradients par rapport aux sorties générateur; surveiller NaN/Inf et ratios adversarial/pénalités.
3. Ajouter des diagnostics d’intersection des violations par ligne et par classe; conserver la sentinelle non résolue et son masque ciblé.
4. Versionner configuration et checkpoint B révisés sans écraser A0; refaire le smoke test de gradients puis l’entraînement seulement après validation de ces prérequis.
5. Garder le test indépendant et non lu jusqu’à l’évaluation finale.

## 9. Conclusion demandée (A–E)

### A. Causes les mieux étayées

1. Pénalité entière calculée en unités brutes sans échelle par variable: gradient paramétrique ≈1,20×10⁶ fois l’adversarial au checkpoint.
2. Pénalités d’égalités dominantes et non satisfaites: 92,1 % des pénalités cumulées; 100 % des exemples B violent chacune des cinq relations.
3. Dégradation distributionnelle large: 63/64 KS par variable et 12/12 KS par classe augmentent; plusieurs corrélations réelles positives deviennent négatives dans B.
4. Toutes les lignes restent invalides malgré les diminutions des violations négatives et de quelques bornes.

### B. Problèmes de code, de formulation et d’architecture

- **Code/formulation:** la pénalité entière omet la normalisation par robust scale; les gradients traversent les facteurs d’inverse scaling. Les normes de gradient historique ne sont pas journalisées, empêchant d’observer à quel moment cette domination s’installe.
- **Schéma/formulation:** les égalités Subflow packets = total et le doublon `.1` requièrent confirmation; segment means sont soutenues par les formules CICFlowMeter. Down/Up Ratio entier reste provisoire.
- **Limite du modèle:** MLP conditionnel partagé sur toutes les classes, seulement 100 générations/classe pour l’audit, entraînement CPU réduit; l’audit ne permet pas d’isoler les effets d’architecture ni de la rareté. Cela ne suffit pas à expliquer les défauts de normalisation constatés.

### C. Corrections à étudier pour B (sans les appliquer ici)

Normaliser chaque terme de distance entière avant la pénalité périodique; instrumenter gradient L2 par famille et par époque; valider chaque relation au regard des définitions et des données; tester séparément les poids et `tau`; suivre intersections des règles et distributions/corrélations avec le même protocole. Conserver A0 immuable et versionner tout B corrigé.

### D. Préparation de C

Commencer C uniquement après un B corrigé et vérifié. Étudier l’équilibrage conditionnel à partir des fréquences train, suivre les métriques et la plausibilité par classe rare, et comparer avec les mêmes classes, features, graines et références A0/B. Les résultats actuels montrent une dégradation dans toutes les classes, donc C ne doit pas être présenté comme le remède présumé à une cause uniquement liée au déséquilibre.

### E. Décision

**1. B nécessite des corrections avant toute comparaison supplémentaire.** Les défauts de normalisation des gradients, les 100 % de lignes invalides et l’aggravation presque générale des distributions sont des preuves directes. C n’est pas commencé.

## Fichiers produits

Les CSV et graphiques de cet audit sont enregistrés sous `results/tables/` et `results/figures/`, notamment `model_b_distribution_statistics.csv`, `model_b_correlation_diagnostic.csv`, `model_b_checkpoint_gradient_diagnostic.csv` et les tableaux par classe. Aucun fichier de données, source, configuration d’expérience ou checkpoint n’a été modifié.
