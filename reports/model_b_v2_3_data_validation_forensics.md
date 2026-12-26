# Investigation forensique — validateur B v2.3

## Décision

**READY_FOR_VALIDATOR_CORRECTION_REVIEW**

La cause des 960 lignes invalides est reproduite : le chemin de calibration convertit les valeurs standardisées en `float32` avant l'inversion du scaler; l'inversion en `float64` sur ces mêmes observations est strictement valide (0/960), tandis que la conversion intermédiaire en `float32` entraîne 960/960 lignes invalides. La correction peut être examinée, mais elle n'est pas appliquée ici. Ce statut autorise uniquement une revue de correction du validateur/pipeline, pas l'entraînement de B v2.

## Parcours des données observé

- `data/processed/train.csv` est déjà transformé par le scaler de la préparation initiale. Il s'agit du jeu train traité, et non des CSV CIC bruts avant leur préparation.
- `src/data/prepare_model_b_v2_data.py::_load_raw_selected` lit les anciennes colonnes et applique une seule inversion, `z * old_scale + old_mean`, avec des tableaux NumPy `float64`. La sélection des 61 features se fait par leurs noms, via leur index dans `old_features`; aucun décalage de colonnes n'est indiqué par ce code.
- Le `StandardScaler.partial_fit` est ajusté uniquement sur les lignes fit en unités natives; il ne voit pas le monitor. Les lignes sont transformées puis écrites dans `train_fit.csv` et `train_monitor.csv` avec `%.17g` : ces deux fichiers contiennent des valeurs standardisées, sérialisées en précision suffisante pour le `float64`.
- La configuration et les paramètres versionnés définissent 61 features nommées et les mêmes clés de moyenne/échelle. Les alias sont supprimés par sélection nommée avant l'ajustement du nouveau scaler.
- `constraint_validator_v2.validate_frame_v2` convertit les colonnes reçues en `float64`, mais ne devine pas leur espace : les règles d'unités natives n'ont de sens qu'après inversion.
- Dans `calibrate_model_b_v2_weights.py::read_fit_sample_and_audit`, le réservoir source conserve du `float64`, puis les lots sont créés avec `np.asarray(..., dtype=np.float32)`. Dans `main`, `real.numpy().astype(np.float64) * scale + mean` promeut ensuite les valeurs déjà arrondies en `float32`; la précision perdue n'est pas restaurée. Cette reconstruction D est exactement celle transmise au validateur (E).

## Protocole de comparaison

Les identifiants d'observation n'étaient pas enregistrés dans les artefacts de calibration. Les mêmes 960 lignes ont donc été reconstruites de façon déterministe : échantillonnage réservoir par classe, seed 44117, 80 observations par classe, permutation en huit lots de 10 observations par classe, soit 120 lignes/lot et 12 classes. Le seed de séparation fit/monitor est 271828. Les positions correspondantes dans `train.csv` ont été retrouvées en rejouant la sélection monitor par classe. Les noms de classe sont présents dans les CSV de diagnostic; aucun identifiant de flux, IP ou contenu réseau n'est exporté.

Les étapes comparées :

| Étape | Représentation / contrôle |
|---|---|
| A | Valeurs natives reconstruites depuis les lignes correspondantes de `train.csv`, par inversion de son scaler initial |
| B | Valeurs standardisées stockées dans `train_fit.csv`; règles natives non applicables directement |
| C | Inversion du scaler B v2 en `float64` depuis B |
| D | Conversion B vers `float32`, puis inversion en calcul `float64` |
| E | Valeurs effectivement fournies au validateur par la calibration; identiques à D |

Résultat des étapes A/C/D/E : A **0/960** invalides, C **0/960**, D **960/960**, E **960/960**. Chaque lot D/E est à 120/120 invalide. B est explicitement noté non applicable dans le tableau plutôt que validé à tort en unités natives. Les détails par lot, groupe/classe et règle sont dans [le tableau de comparaison](../results/tables/model_b_v2_3_validation_stage_comparison.csv).

## Cause des échecs numériques

Ce n'est pas une perte pendant l'écriture/lecture CSV, un double inverse ou un mauvais alignement de features : A et C concordent à l'erreur d'arrondi du stockage et restent valides. Sur les features prioritaires, l'écart maximal A→C est au plus (3.0\times10^{-8}). Par exemple, l'erreur maximale A→C est (2.6\times10^{-9}) pour `Fwd Header Length`, nulle pour `Destination Port`, (1.0\times10^{-10}) pour `min_seg_size_forward`, et (3.0\times10^{-8}) pour `Idle Max`.

En D, les pertes sont mesurables après inverse du scaler. Écarts absolus D→C sur 960 lignes :

| Feature | Max | Médiane | Q95 | Violations d'intégralité |
|---|---:|---:|---:|---:|
| Fwd Header Length | 0.0015680 | 0.0004632 | 0.0013940 | 960 |
| Bwd Header Length | 0.0002239 | 0.0001083 | 0.0001855 | 960 |
| Destination Port | 0.0021118 | 0.0002128 | 0.0002266 | 905 |
| min_seg_size_forward | 0.0001446 | 0.0000468 | 0.0001446 | 960 |
| Subflow Bwd Bytes | 0.0021317 | 0.0001760 | 0.0011111 | 959 |
| Idle Min | 3.8982 | 0.3759 | 1.4201 | n/a |
| Idle Mean | 2.8997 | 0.3658 | 1.7583 | n/a |
| Idle Max | 3.1344 | 0.3319 | 2.0102 | n/a |

Les tolérances actuelles du validateur sont `1e-6 + 1e-9 × max(1, |x|)`. Ainsi, une valeur native entière telle que 20 peut devenir 19.99909 après le détour par `float32`; l'écart provient ici de l'échelle inverse multipliée par la quantification du score standardisé. Une valeur synthétique non entière ne doit pas être acceptée sur la base de ces seuls écarts : la correction la plus étroite à examiner est de supprimer le détour `float32` pour les données réelles de l'audit et d'effectuer l'inversion en `float64`. Pour des sorties de générateur en `float32`, l'audit doit distinguer la précision de calcul d'une vraie non-intégralité; ne pas généraliser une tolérance large sans test spécifique et fixtures négatives.

Le tableau par feature comprend max, médiane, Q95, erreur relative et écarts à l'entier le plus proche pour C et D : [analyse de précision](../results/tables/model_b_v2_3_feature_precision_analysis.csv).

## Ordre, Idle et sentinelles

Sur les mêmes lignes A et C, aucune règle dure, y compris les huit relations min/moyenne/max, n'est violée. Les paramètres des trois features Idle sont indexés par leur nom; l'inversion par feature respecte donc le même ordre d'unités. En D, la conversion suffit à provoquer notamment 108 violations de `Idle Min ≤ Idle Mean ≤ Idle Max` dans chacun des huit lots. Cela concerne fréquemment des valeurs égales ou très proches, transformées avec des erreurs différentes par leurs échelles; cette cause numérique ne doit pas être confondue avec une relation source incorrecte.

Le lot aléatoire de 960 ne contient aucune occurrence de `Flow IAT Min = -1`; la sentinelle reste donc non évaluée par cet échantillon. Elle demeure une exception non résolue dans le schéma. Le décompte de 2 308 occurrences est celui du train préparé selon les audits antérieurs, non un résultat de ce sous-échantillon. La règle conditionnelle actuelle masque les tests concernés pour cette sentinelle, sans masquer les autres contraintes.

## Pourquoi le contrôle 120 lignes différait

Le contrôle précédent a lu `train_monitor.csv`, sélectionné les 10 premières lignes par classe (120 lignes), reconstruit les unités natives en `float64`, puis appelé le même validateur et le même schéma : 0/120 invalide. Rejoué sur ces mêmes lignes, le détour `float32` donne 120/120 invalides. Le protocole 120 ne testait ni le même échantillon ni la même précision intermédiaire que la calibration; le résultat 960/960 reflète la conversion de calibration, pas une invalidité intrinsèque du train fit.

## Règles candidates de compteurs

L'audit antérieur a observé zéro exception aux quatre bornes sur 1 589 039 lignes de `train_fit`. Cela reste une observation empirique, pas une preuve suffisante pour en faire des règles dures. CICFlowMeter documente `Fwd PSH Flags` comme compte directionnel des paquets PSH dans le sens forward, et les compteurs SYN/PSH/URG comme occurrences globales de drapeaux de paquet. Le code de référence incrémente le compteur directionnel dans la branche forward et les compteurs globaux lors du traitement de chaque paquet ([ReadMe CICFlowMeter](https://github.com/jordan178169/CICFlowMeter/blob/master/ReadMe.txt), [BasicFlow.java](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java)).

| Relation candidate | Portée | Justification technique | Décision prudente |
|---|---|---|---|
| Fwd PSH Flags ≤ Total Fwd Packets | Directionnelle | Chaque occurrence PSH forward est un paquet forward | Indicateur empirique / candidate souple; confirmer la version/exporteur CICFlowMeter du dataset |
| SYN Flag Count ≤ Total Fwd Packets + Total Backward Packets | Globale | Compte de paquets SYN sur le total de paquets du flux | Indicateur empirique / candidate souple |
| PSH Flag Count ≤ Total Fwd Packets + Total Backward Packets | Globale | Même raisonnement pour PSH | Indicateur empirique / candidate souple |
| URG Flag Count ≤ Total Fwd Packets + Total Backward Packets | Globale | Même raisonnement pour URG | Indicateur empirique / candidate souple |

Les relations sont sémantiquement plausibles pour l'implémentation documentée, mais la version exacte qui a produit CIC-IDS2017 n'est pas attestée ici. Les maintenir comme contrôles audit/indicateurs empiriques; ne pas les promouvoir sur la seule base de zéro violation train-fit.

## Corrections à soumettre à revue (non appliquées)

1. Dans le diagnostic/calcul réel de calibration, conserver les lots standardisés en `float64` jusqu'à l'inversion; cela devrait reproduire le chemin données réelles et rétablir les règles natives sur l'échantillon.
2. Pour les sorties du générateur, préciser le contrat numérique du validateur : valeurs natives reconstruites en précision disponible, tolérance motivée par une borne de propagation mesurée, et test de sorties réellement non entières. Une tolérance ne doit pas masquer les écarts artificiels.
3. Garder les règles compteur candidates en audit seulement jusqu'à confirmation de l'implémentation CICFlowMeter exacte. Laisser la sentinelle Flow IAT Min non résolue.
4. Après revue, corriger le pipeline/validateur, rejouer les fixtures positives et négatives, puis refaire la calibration. Aucune de ces actions n'est effectuée dans cette investigation.

## Limites et intégrité

- Les identifiants de lignes de calibration n'étaient pas persistés. Les 960 observations ont été reconstruites déterministement à partir du protocole et remappées aux lignes train; ce n'est pas une revendication d'ID historique enregistré.
- L'étape A est la représentation native obtenue à partir de `train.csv` après la préparation CIC initiale. Les lignes des CSV CIC bruts avant cette préparation ne sont pas conservées comme provenance individuelle dans l'échantillon; l'audit ne prétend donc pas comparer les octets source bruts.
- Les statistiques de cet audit sont celles des 960 lignes train-fit reconstruites et du contrôle monitor de 120 lignes; elles ne sont pas généralisées à tout le dataset.
- Les contrôles compteurs complets sont reportés depuis l'audit train-fit antérieur; aucune contrainte candidate n'est promue.

**Aucun entraînement ni optimizer n'a été lancé. Aucun jeu synthétique n'a été généré. `test.csv` n'a pas été ouvert ou lu. Aucune donnée originale, aucun validateur/configuration préexistants et aucun checkpoint A0/B v1 n'a été modifié.**

