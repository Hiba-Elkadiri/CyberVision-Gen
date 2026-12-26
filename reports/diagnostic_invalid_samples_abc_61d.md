# Diagnostic scientifique des sorties invalides A/B/C — 19 décembre 2026

## Conclusion

**Les sorties A61, B v2.2 et C61 du pilote ne reproduisent pas les distributions des flux réels et échouent sur de nombreuses règles simultanées.** La cause immédiate est confirmée : les vecteurs produits par les générateurs sont fortement hors distribution, souvent négatifs, non entiers et incohérents entre variables. Ce n'est pas un artefact de l'inversion du scaler ni de la comparaison float32/float64. B réduit certaines incidences par rapport à A, mais l'écart reste majeur; C reste proche des défauts de A.

Les 15 mises à jour du générateur effectuées par modèle pendant le pilote sont très insuffisantes pour évaluer convergence. Elles ont fait évoluer les losses, mais pas appris une approximation utilisable des distributions réelles. **Je ne recommande ni un entraînement complet ni une recalibration des poids à partir de ce pilote.** Il faut d'abord traiter les anomalies négatives rares des données réelles, puis travailler sur la représentation et l'initialisation/apprentissage du générateur. Les contraintes ne sont pas retirées.

## Périmètre et protocole

- Checkpoints lus : A61 pilote v1, B v2.2 pilote v1 et C61 pilote v2 corrigé. Le premier C v1, dont le sampling était identique à A à cause du plafond du réservoir, est exclu.
- Pour mesurer les contraintes détaillées et les distributions, chaque checkpoint a généré en mémoire 100 lignes par classe, soit 1 200 lignes équilibrées sur 12 classes, avec seeds fixes. Les sorties de validation originales des historiques restent 240/240 invalides à chaque époque; les 1 200 lignes servent à décomposer cette observation, elles ne sont pas un dataset exporté.
- Les partitions réelles complètes ont été auditées en flux : train_fit 1 589 039 lignes et train_monitor 176 560 lignes. Pour les statistiques de distribution, un échantillon déterministe de 100 lignes/classe a été retenu dans chacune.
- Une « incidence de violation » désigne une règle enfreinte sur une ligne. Une ligne qui viole 55 règles contribue 55 fois aux sommes par règle. La table des contraintes donne chaque taux exact; les compteurs empiriques sont marqués non durs.
- Aucun optimizer, pas d'entraînement, aucune réparation ou export synthétique n'a été effectué. `test.csv` n'a pas été ouvert. Les empreintes des checkpoints pilotes sont restées inchangées.

## 1. Décomposition des contraintes

### Taux global et violations simultanées

| Modèle | Lignes diagnostiques | Lignes invalides | Taux invalide | Violations dures moyennes par ligne | Étendue observée | Lignes avec plusieurs règles enfreintes |
|---|---:|---:|---:|---:|---:|---:|
| A61 | 1 200 | 1 200 | 100 % | 55,11 | 47–64 | 1 200 |
| B v2.2 | 1 200 | 1 200 | 100 % | 52,09 | 43–63 | 1 200 |
| C61 corrigé | 1 200 | 1 200 | 100 % | 57,24 | 48–66 | 1 200 |

Il n'y a **aucune** ligne valide ni ligne avec une seule violation. Les 100 lignes générées pour chacune des 12 classes sont invalides pour chacun des trois modèles. Aucune sortie ne contient NaN ou Inf.

### Incidences agrégées par famille

Les « incidences » ci-dessous sont des sommes sur les règles de la famille; les taux sont la moyenne des taux de violation des règles de cette famille. Les règles non finies sont toutes à zéro.

| Famille dure | Règles | A incidences / taux moyen | B incidences / taux moyen | C incidences / taux moyen |
|---|---:|---:|---:|---:|
| Non-négativité | 58 | 20 515 / 29,48 % | 17 009 / 24,44 % | 22 662 / 32,56 % |
| Intégralité | 33 | 39 375 / 99,43 % | 39 373 / 99,43 % | 39 352 / 99,37 % |
| Bornes générales | 1 | 139 / 11,58 % | 59 / 4,92 % | 327 / 27,25 % |
| Bornes avec sentinelle documentée | 2 | 1 / 0,04 % | 0 / 0 % | 0 / 0 % |
| Min ≤ moyenne ≤ max | 8 | 5 785 / 60,26 % | 5 557 / 57,89 % | 6 164 / 64,21 % |
| Flow IAT Min négatif hors sentinelle -1 | 1 | 314 / 26,17 % | 513 / 42,75 % | 180 / 15,00 % |

L'intégralité est le défaut le plus systématique : 21 des 33 règles entières sont violées par 100 % des sorties A; 22 pour B; 21 pour C. `Destination Port` est non entier dans 1 200/1 200 sorties de chaque modèle. Les compteurs de paquets et longueurs de paquets sont souvent non entiers. B n'a donc pas appris la quantification des variables malgré la pénalité d'intégralité.

Règles particulièrement fréquentes :

| Règle | A | B v2.2 | C corrigé |
|---|---:|---:|---:|
| `Bwd Packets/s < 0` | 1 200 (100 %) | 1 106 (92,17 %) | 1 200 (100 %) |
| `Fwd Packet Length Min ≤ Mean ≤ Max` | 1 200 (100 %) | 1 197 (99,75 %) | 1 200 (100 %) |
| `Destination Port` hors bornes | 139 (11,58 %) | 59 (4,92 %) | 327 (27,25 %) |
| `Flow IAT Min` négatif hors -1 | 314 (26,17 %) | 513 (42,75 %) | 180 (15,00 %) |

Les différences de niveau entre A/B/C existent, mais leurs défauts de fond sont communs : sorties continues pour des features entières, composantes négatives et désaccords importants entre variables qui devraient être liées.

### Exemples concrets

Une sortie A `FTP-Patator` enfreint 64 contraintes. Pour cette même ligne, `Fwd Packet Length Min = 77,71`, `Mean = -44,22`, `Max = -334,12`; `Total Fwd Packets = 304,02` et `Destination Port = 353,68`. Elle viole donc à la fois l'ordre min/moyenne/max, l'intégralité et d'autres règles de non-négativité.

Une ligne réelle train_fit `DDoS` présente `Flow IAT Min = -12` et `Fwd IAT Min = -12`, tandis que ses autres caractéristiques citées sont positives. Cela ne correspond pas à la sentinelle documentée `Flow IAT Min = -1`; aucune réparation n'a été appliquée.

Une autre ligne réelle `BENIGN` a `Flow Duration = -1`, `Flow IAT Mean/Max = -1`, `Flow Packets/s = -2 000 000` et `Flow Bytes/s = -12 000 000`. Ce motif ressemble à une ligne de flux invalide ou à des valeurs sentinelles coordonnées, mais cette interprétation n'est pas documentée et reste une hypothèse.

Exemples détaillés sans réécriture : [sorties générées](../results/tables/diagnostic_invalid_samples_abc_61d_violation_examples.csv) et [lignes réelles invalides](../results/tables/diagnostic_invalid_samples_abc_61d_real_invalid_examples.csv).

## 2. Compatibilité des contraintes avec le réel

| Partition réelle | Lignes | Invalides dures | Taux | Incidences négatives principales |
|---|---:|---:|---:|---|
| train_fit complet | 1 589 039 | 205 | 0,01290 % | Flow IAT Min 106; Flow Duration, Flow IAT Mean, Flow IAT Max et Flow Packets/s 64 chacun; Flow Bytes/s 45 |
| train_monitor complet | 176 560 | 17 | 0,00963 % | Flow IAT Min 9; Flow Duration, Flow IAT Mean, Flow IAT Max et Flow Packets/s 6 chacun; Flow Bytes/s 2 |

Dans ces partitions complètes, les invalidités dures observées proviennent des règles de non-négativité. Les 61 features sont finies; aucune violation d'intégralité, de borne ou de relation min/moyenne/max n'est observée dans le réel audité. Les valeurs entières, notamment `Down/Up Ratio`, sont donc compatibles avec les partitions vérifiées.

Les négatifs de `Flow IAT Min` hors -1 vont de -2 à -14 : 106 cas train_fit et 9 monitor. `Fwd IAT Min` a 10 cas négatifs train_fit et 2 monitor, de -1 à -12; aucun sentinel n'est défini pour cette feature. Les valeurs de `Fwd Header Length`, `Bwd Header Length` et `min_seg_size_forward` incluent des nombres négatifs de très grande amplitude, jusqu'à environ -32,2 milliards, -1,07 milliard et -536,9 millions respectivement. Elles ne peuvent pas s'expliquer par un arrondi float32 d'une valeur de cette échelle. Leur origine n'est pas établie avec le seul train préparé.

Les moniteurs empiriques de compteurs confirment pourquoi ils restent non durs : `Subflow Bwd Bytes == Total Length of Bwd Packets` diffère sur 114 lignes train_fit et 13 monitor; `Subflow Fwd Bytes == Total Length of Fwd Packets` diffère sur 1 ligne monitor. Ces écarts ne rendent pas les lignes invalides.

**Conclusion sur le schéma :** les règles d'intégralité, de bornes et d'ordre sont respectées par le réel complet. La non-négativité décrit la grande majorité du dataset, mais n'est pas vraie pour tous les enregistrements préparés; les 205/17 lignes hors domaine doivent être investiguées et gardées visibles. Il n'y a aucune justification pour élargir les règles afin de faire passer les sorties GAN.

## 3. Distributions réelles et générées

Les statistiques sont en unités natives, après inverse du scaler, et reposent sur 100 lignes par classe dans les deux échantillons réels et 100 sorties générées par classe. Les classes sont équilibrées pour éviter que BENIGN masque les classes rares. La table annexe donne min, max, moyenne, médiane et écart-type des 61 variables pour toutes les sources.

| Feature / source | Min | Médiane | Moyenne | Écart-type | Max |
|---|---:|---:|---:|---:|---:|
| **Bwd Packets/s — réel fit** | 0 | 0,351 | 6 022 | 28 953 | 500 000 |
| réel monitor | 0 | 0,529 | 5 461 | 22 581 | 333 333 |
| A généré | -51 989 | -26 613 | -26 725 | 7 659 | -4 649 |
| B généré | -34 228 | -10 759 | -10 707 | 7 353 | 11 874 |
| C généré | -51 451 | -26 543 | -26 534 | 8 031 | -1 135 |
| **Fwd Packet Length Min — réel fit** | 0 | 0 | 3,89 | 28,24 | 520 |
| réel monitor | 0 | 0 | 3,58 | 24,58 | 356 |
| A généré | 48,59 | 96,11 | 95,60 | 12,88 | 131,67 |
| B généré | 41,84 | 85,99 | 85,91 | 13,68 | 125,08 |
| C généré | 51,87 | 92,90 | 92,51 | 13,23 | 131,25 |
| **Fwd Header Length — réel fit** | 20 | 104 | 206,82 | 385,42 | 6 504 |
| réel monitor | 20 | 104 | 279,25 | 886,13 | 20 340 |
| A généré | -35,67 M | -15,25 M | -15,17 M | 5,76 M | 3,34 M |
| B généré | -23,39 M | -3,17 M | -3,41 M | 5,70 M | 14,01 M |
| C généré | -37,26 M | -17,32 M | -17,51 M | 5,91 M | -1,21 M |

Sur les 61 marginales, la médiane des distances KS par feature entre les sorties et le train_fit vaut **0,738 pour A, 0,681 pour B et 0,743 pour C** (0 signifie distributions empiriques identiques; 1, séparation complète dans l'échantillon). Les maxima atteignent 1,0 pour plusieurs features. B est légèrement moins éloigné sur cette mesure descriptive, mais demeure très loin du réel; ces petits échantillons et ce pilote ne constituent pas une comparaison scientifique de qualité.

Les distributions générées ont aussi des signes ou échelles incompatibles avec le réel : plusieurs features de taux sont négatives; `Fwd Packet Length Min` est presque toujours autour de 40–130 alors que sa médiane réelle est 0; les compteurs de paquets ont des valeurs décimales et parfois négatives. Les losses n'ont pas convergé vers des marges réalistes.

## 4. Audit numérique et ordre des transformations

- L'ordre des 61 features du prétraitement, du schéma v2.2 et de chacun des trois checkpoints est identique; aucune feature n'est dupliquée ou décalée.
- Les métadonnées indiquent que le nouveau `StandardScaler` est ajusté sur `train_fit` seulement; `train_monitor` reçoit la même transformation. Le générateur sort des z-scores float32. L'évaluation promeut ces valeurs en float64 puis applique une seule fois `native = z * scale + mean`.
- Pour B, l'inversion PyTorch de la loss de plausibilité et l'inversion NumPy de l'évaluateur ont donné une différence maximale de **0** sur le même lot de 1 200 lignes et exactement les mêmes 1 200 lignes invalides.
- Comparer le forward du checkpoint en float32 à un contre-factuel avec les mêmes poids/noise convertis en float64 donne au plus `8,1e-7` d'écart standardisé. L'écart natif maximal est de 18,9 à 21,1 unités sur les features de très grande échelle, mais **aucune ligne ne change de statut de validité** entre les deux chemins. Ce n'est pas la source des invalidités massives.
- Les réels invalides ont des valeurs négatives pouvant être de -1, -12 ou de très grandes amplitudes. Ces valeurs sont présentes après l'inversion train-only; leur provenance antérieure (valeur CICFlowMeter, sentinelle non documentée, overflow, ou prétraitement historique) ne peut pas être tranchée avec ces seuls fichiers.

Le pipeline numérique qui relie checkpoint, scaler et validateur n'a pas de défaut de correspondance démontré. La conversion float32 de la sortie entraîne une petite quantification, mais elle ne crée pas les violations observées.

## 5. Apprentissage, losses et gradients

| Modèle | Critic loss époque 1 → 3 | Generator loss époque 1 → 3 | GP époque 1 → 3 |
|---|---|---|---|
| A61 | 9,1958 → 8,8710 → 8,4422 | -0,0075 → -0,0554 → -0,1529 | 0,9221 → 0,8879 → 0,8380 |
| B v2.2 | 9,1902 → 8,8619 → 8,4232 | 0,0375 → -0,0147 → -0,0974 | 0,9220 → 0,8884 → 0,8394 |
| C61 corrigé | 9,2264 → 8,8956 → 8,4995 | -0,0085 → -0,0527 → -0,1455 | 0,9244 → 0,8906 → 0,8447 |

Ces variations confirment que les pas d'optimisation ont été exécutés, mais les pertes Wasserstein ne sont pas des métriques de qualité monotones. Le taux de validité reste 100 % invalide et les KS sont très élevées : **aucune preuve que le générateur ait appris les distributions réelles**. Le pilote ne compte que 15 pas générateur, contre 2 000 dans la proposition complète.

Au checkpoint B, les losses brutes de pénalité finale sont : non-négativité 0,00954; intégralité 0,07543; bornes 0,000126; ordre 0,01017. Après pondération, le total plausibilité vaut 0,01924. Une sonde post-hoc sur 120 valeurs (10 par classe, aucun optimizer) mesure un ratio de norme de gradient paramètres **plausibilité combinée / adversarial = 0,211** et un cosinus **-0,279**. Les ratios pondérés individuels sont 0,169 (non-négativité), 0,105 (intégralité), 0,016 (bornes) et 0,055 (ordre). Les gradients sont finis.

Les pénalités ont donc une composante opposée à l'adversarial, mais leur gradient combiné est inférieur à celui de l'adversarial au checkpoint final; elles ne dominent pas simplement la loss. Le premier probe B montrait un ratio brut entier 4,12, mais, avec poids 0,1, cela représente 0,41 pondéré. Les objectifs ne sont pas parfaitement alignés, toutefois le diagnostic principal reste le sous-apprentissage et la grande inadéquation des marginales après trop peu de pas, non une explosion de gradients.

## 6. Causes retenues et hypothèses

### Causes confirmées

1. **Sous-apprentissage extrême du pilote :** seulement 15 mises à jour générateur par modèle; la convergence n'est pas testée.
2. **Mauvais support / mauvaise échelle native :** les sorties dénormalisées s'écartent beaucoup des réels, parfois de plusieurs millions ou dizaines de millions, et ont des signes négatifs impossibles selon le schéma.
3. **Dépendances structurelles non apprises :** les ordres min/moyenne/max échouent sur environ 58–64 % des 8 relations en moyenne; le triplet des longueurs de paquets échoue sur 99,75–100 %.
4. **Sorties continues pour variables discrètes :** presque toutes les contraintes d'intégralité sont violées; l'architecture n'a aucune tête discrète/structurelle.
5. **B ne masque pas ces causes :** ses pénalités sont actives et ses gradients sont finis, mais ses sorties restent invalides. C utilise bien une probabilité de classe inverse-racine après correction; cela n'a pas résolu la plausibilité sur ce pilote.

### Hypothèses à vérifier

- Les clusters réels `Flow Duration = -1` avec taux négatifs pourraient correspondre à une sentinelle de flux mal formé ou à une règle de calcul du débit non définie; cette convention n'est pas dans le schéma.
- Les énormes valeurs négatives de longueurs d'en-tête/segment pourraient indiquer overflow ou corruption en amont, mais cette cause n'est pas prouvée.
- La combinaison StandardScaler + MLP linéaire de sortie peut rendre les queues de distributions très asymétriques difficiles à apprendre. L'écart observé est compatible avec cette hypothèse, sans isoler l'architecture du nombre d'itérations.

## 7. Corrections envisageables et tests requis

| Priorité | Piste (proposition, non appliquée) | Pourquoi | Tests avant adoption |
|---|---|---|---|
| 1 | Enquêter sur les 205/17 lignes réelles négatives et les valeurs sentinelles non documentées; conserver les données intactes pendant l'enquête. | Le validateur strict rejette une fraction faible mais non nulle du vrai train; certaines valeurs ont des motifs coordonnés ou des amplitudes extrêmes. | Reproduire le comptage par partition/classe; tracer chaque feature impliquée; vérifier les chemins d'inversion du scaler et les valeurs préparées; tests de régression pour les patterns confirmés. Aucune exclusion ou nouvelle sentinelle sans justification. |
| 2 | Évaluer une représentation mieux adaptée aux queues et features discrètes/structurées, d'abord sur expérimentation isolée. | MLP continu apprend mal les supports entiers, non négatifs, les bornes et les relations en 15 pas. | Transformations ajustées sur train_fit uniquement; inverse exact et stabilité numérique; tests d'intégralité, bornes, sentinelles et min/moyenne/max; comparer marginales/KS par classe, diversité et monitor réel. |
| 3 | Si le MLP est conservé, tester une sortie structurée par familles de variables (bornes, compteurs, triplets ordonnés) comme variante séparée. | Les sorties indépendantes violent beaucoup de dépendances; une paramétrisation ordonnée pourrait prévenir certaines violations sans post-traitement silencieux. | Tests unitaires prouvant les contraintes avant inverse scaler; vérifier que la distribution conditionnelle et les sentinelles restent modélisables; mesurer gradients et biais de marges. Tout changement doit rester versionné et comparé au MLP de base. |
| 4 | Refaire une sonde de gradients seulement après stabilisation de la représentation et sur plusieurs lots/classes. | Le probe actuel est fini et les pénalités ne dominent pas le gradient total; recalibrer maintenant risquerait de compenser les défauts de représentation. | Normes/cosinus par lot et par classe; pertes pondérées; checks NaN/Inf; alignement entre pertes différentiables et décompte exact du validateur. |

Ne pas réduire les contraintes à cause des échecs du GAN. Pour les rares négatifs réels, décider séparément s'ils sont des anomalies à documenter ou des sentinelles validées, sans réparer ces données dans ce diagnostic.

## Données d'appui

- [Comptages par règle et par classe](../results/tables/diagnostic_invalid_samples_abc_61d_constraint_counts.csv)
- [Statistiques natives des 61 features et KS](../results/tables/diagnostic_invalid_samples_abc_61d_feature_distributions.csv)
- [Chevauchement des violations par ligne](../results/tables/diagnostic_invalid_samples_abc_61d_violation_overlap.csv)
- [Exemples de sorties générées invalides](../results/tables/diagnostic_invalid_samples_abc_61d_violation_examples.csv)
- [Exemples de réels invalides](../results/tables/diagnostic_invalid_samples_abc_61d_real_invalid_examples.csv)
- [Résumé technique, erreurs float32/float64 et gradients B](../results/tables/diagnostic_invalid_samples_abc_61d_summary.json)
- [Script de diagnostic read-only](../src/evaluation/diagnose_invalid_samples_abc_61d.py)

## Recommandation

**Correction prioritaire : investigation de la qualité/lineage de quelques valeurs réelles négatives, puis amélioration/évaluation de la représentation et de la capacité d'apprentissage avant tout entraînement complet.** Le pipeline de scaler et d'ordre des features ne montre pas de faute expliquant les invalidités. Un recalibrage de B seul n'est pas justifié par les gradients observés. Une architecture à sorties structurées peut être testée comme variante, mais le pilote de 15 mises à jour ne permet pas encore de condamner le MLP ni de conclure à une convergence.

Aucune correction de modèle, des règles, des données ou des checkpoints n'a été effectuée. J'attends la validation avant toute modification ou nouvel entraînement.
