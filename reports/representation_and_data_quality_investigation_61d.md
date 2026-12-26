# Investigation des données atypiques et de la représentation 61D

**Date : 19 décembre 2026 — statut : investigation descriptive, aucune modification appliquée**

## Synthèse

Les partitions réelles autorisées confirment trois faits. (1) Les valeurs négatives hors sentinelles existent, mais sont très rares : 205 lignes sur 1 589 039 dans `train_fit` et 17 sur 176 560 dans `train_monitor` échouent au validateur dur, uniquement pour des règles de non-négativité. (2) Les variables déclarées entières sont effectivement entières dans les données natives examinées; pourtant les variables continues peuvent aussi prendre des valeurs entières fréquemment, ce qui exclut une classification binaire simple fondée sur « entier observé = entier sémantique ». (3) Les relations min/moyenne/max sont satisfaites dans le réel audité, mais les masses élevées d’égalités signifient qu’une paramétrisation par écarts strictement positifs déformerait les données.

Les sorties du pilote A/B/C restent toutes invalides (240/240 en monitor après trois époques), avec des KS médianes antérieures élevées (A 0,738; B 0,681; C 0,743). Les 15 mises à jour générateur ne permettent pas de conclure à la convergence ni d’attribuer les écarts à la seule architecture. Aucun entraînement ni aucune génération n’a été effectué pour ce rapport.

## Périmètre et précautions

- Données examinées : partitions train-only `train_fit` (1 589 039 lignes) et `train_monitor` (176 560 lignes), plus audits et artefacts descriptifs déjà produits. `test.csv` n’a pas été lu.
- Les CSV `model_b_v2` sont standardisés. Pour les mesures natives, utiliser exclusivement `scaler_mean`/`scaler_scale` du fichier de paramètres de prétraitement, sans réajuster de transformation sur monitor. Les taux d’intégralité ci-dessous sont calculés après cette inversion. Les très petites valeurs proches de zéro dues à l’arithmétique flottante ne sont pas traitées comme de vrais négatifs.
- Les négatifs et sentinelles restent intacts. Les catégories « sentinelle » et « suspect/anomalie » expriment le statut documentaire actuel, pas une correction ou une exclusion.
- Les cardinalités exactes sur les 1,77 M lignes n’ont pas été recalculées variable par variable dans cette investigation. Les observations de cardinalité sont donc explicitement décrites comme observations sur échantillon dans la section correspondante; aucun nombre distinct exact n’est inventé.

## 1. Audit des valeurs négatives

### Fréquences confirmées par feature

Le tableau rapporte les occurrences d’invalidité négative du validateur sur les partitions complètes. Pour `Flow IAT Min`, les valeurs `-1` documentées sont exemptées et ne figurent donc pas dans la colonne; les autres négatifs sont hors sentinelle. Les minima sont issus des valeurs natives recensées dans l’audit antérieur. La fréquence est faible à l’échelle des partitions, mais les amplitudes de certains minima sont majeures.

| Feature | Négatifs train_fit | Négatifs train_monitor | Amplitude/minimum observé | Classes / statut |
|---|---:|---:|---|---|
| Flow IAT Min, hors `-1` | 106 | 9 | -2 à -14 | Fit : BENIGN 96, DoS Hulk 9, DDoS 1; monitor : BENIGN 9. Négatif non documenté, distinct de la sentinelle. |
| Flow Duration | 64 | 6 invalides (70 négatifs recensés) | minimum -12; 61 lignes à -1 dans fit | Toutes les occurrences négatives observées concernent BENIGN; motif coordonné avec IAT et taux. Origine inconnue. |
| Flow IAT Max | 64 | 6 invalides (70 négatifs recensés) | minimum -12 | Toutes les occurrences négatives observées concernent BENIGN; même motif que Flow Duration. |
| Flow IAT Mean | 64 | 6 invalides (70 négatifs recensés) | minimum -12 | Toutes les occurrences négatives observées concernent BENIGN; même motif que Flow Duration. |
| Flow Packets/s | 64 | 6 invalides (70 négatifs recensés) | jusqu’à -2 000 000 | Toutes les occurrences négatives observées concernent BENIGN; taux potentiellement indéfini, convention non confirmée. |
| Flow Bytes/s | 45 | 2 | minimum -261 000 000; -12 000 000 fréquent (32 fit), -8 000 000 (9 fit) | Les 47 occurrences négatives recensées concernent BENIGN; interprétation de sentinelle non confirmée. |
| Fwd Header Length | 30 | 0 | minimum environ -32 212 234 632 | Les 30 occurrences négatives recensées concernent BENIGN; overflow/corruption possible, non prouvé. |
| min_seg_size_forward | 30 | 0 | minimum environ -536 870 661 | Les 30 occurrences négatives recensées concernent BENIGN; origine inconnue, aucun sentinel documenté. |
| Bwd Header Length | 22 | 0 | minimum environ -1 073 741 320 | Les 22 occurrences négatives recensées concernent BENIGN; origine inconnue. |
| Fwd IAT Min | 10 | 2 | -1 à -12 | Fit : DoS Hulk 6, DDoS 2, DoS GoldenEye 2; monitor : DoS Hulk 2. Aucun sentinel documenté. |

Les 205 lignes invalides de `train_fit` se répartissent entre BENIGN 187, DoS Hulk 14, DDoS 2 et DoS GoldenEye 2. Dans `train_monitor`, BENIGN représente 15 des 17 lignes et DoS Hulk les 2 restantes. Un décompte distinct des valeurs négatives, sentinelles comprises, par classe donne : `Flow IAT Min` BENIGN 2 282, DoS Hulk 124, DDoS 10, DoS GoldenEye 3, FTP-Patator 2 et SSH-Patator 2; `Flow IAT Min` hors -1 donne BENIGN 105, DoS Hulk 9 et DDoS 1. Les autres features négatives du tableau n’apparaissent que dans BENIGN, à l’exception de `Fwd IAT Min` indiquée séparément. Les occurrences par feature se chevauchent : elles ne doivent pas être additionnées comme si elles représentaient des lignes distinctes. Le compte de valeurs négatives de Flow Duration / IAT / Flow Packets/s (70) diffère du nombre d’invalidités du validateur (64 fit + 6 monitor), parce que les deux décomptes ne portent pas exactement sur le même statut de règle; les deux colonnes sont maintenues séparées pour ne pas les confondre.

Des exemples de lignes sont conservés dans l’annexe [exemples réels invalides](../results/tables/diagnostic_invalid_samples_abc_61d_real_invalid_examples.csv). Son champ `row_in_chunk` est un index local au bloc de lecture, pas un identifiant global stable; il ne faut pas le présenter comme un numéro de ligne unique du fichier source.

### Sentinelles et interprétation

- `Flow IAT Min = -1` est une sentinelle non résolue : 2 079 occurrences fit + 229 monitor = 2 308. Elle est majoritairement BENIGN (fit 1 957; monitor 220), mais existe aussi dans DoS Hulk et quelques autres classes. Ne pas assimiler les valeurs -2…-14 à cette sentinelle.
- `Init_Win_bytes_forward = -1` : 509 521 fit et 56 244 monitor; `Init_Win_bytes_backward = -1` : 727 740 fit et 80 575 monitor. Ce sont des sentinelles documentées dans le schéma actuel et les règles les prennent explicitement en charge.
- Le motif BENIGN avec `Flow Duration`, `Flow IAT Mean/Max` égaux à -1 et taux négatifs (par ex. -2 M paquets/s, -12 M octets/s) suggère un cas coordonné de flux invalide ou de débit indéfini. Cela reste une hypothèse : le dataset préparé seul ne permet pas de confirmer la convention à la source.
- Les énormes longueurs d’en-tête/segment négatives sont confirmées dans les valeurs natives préparées. L’overflow ou une corruption antérieure est plausible, mais non démontré; aucune réparation ni suppression n’est justifiée ici.

**Décision descriptive :** non-négativité est une règle cohérente avec presque tout le jeu, mais pas universelle pour les données préparées. Garder les exceptions visibles et résoudre leur provenance avant toute décision de nettoyage ou de modélisation par sentinelle.

## 2. Type et discrétisation des 61 variables

Le schéma v2.2 déclare 33 variables à valeurs entières et 28 continues. Le tableau donne le pourcentage de valeurs natives à distance ≤ 10⁻⁶ d’un entier, agrégé sur fit + monitor. Il mesure le support observé et non la nature sémantique à lui seul. Plusieurs variables continues sont souvent entières dans les données, tandis que plusieurs autres ont une forte part fractionnaire.

| Feature | Type déclaré | Valeurs entières observées (%) |
|---|---|---:|
| Average Packet Size | Continue | 38,25 |
| Packet Length Mean | Continue | 29,99 |
| Fwd IAT Max | Entière | 100 |
| Flow Duration | Entière | 100 |
| Flow IAT Max | Continue | 100 |
| Subflow Fwd Bytes | Entière | 100 |
| Total Length of Fwd Packets | Entière | 100 |
| Fwd IAT Mean | Continue | 69,76 |
| Fwd Packet Length Max | Entière | 100 |
| Flow Packets/s | Continue | 4,16 |
| Fwd Packets/s | Continue | 4,11 |
| Flow IAT Mean | Continue | 45,86 |
| Packet Length Std | Continue | 19,88 |
| Packet Length Variance | Continue | 27,50 |
| Max Packet Length | Entière | 100 |
| Fwd Header Length | Entière | 100 |
| Fwd IAT Total | Entière | 100 |
| Fwd Packet Length Mean | Continue | 62,21 |
| Flow IAT Std | Continue | 41,94 |
| Bwd Packets/s | Continue | 15,39 |
| Flow Bytes/s | Continue | 14,06 |
| Bwd Packet Length Mean | Continue | 67,94 |
| Bwd Header Length | Entière | 100 |
| Fwd IAT Std | Continue | 62,68 |
| Total Length of Bwd Packets | Entière | 100 |
| Subflow Bwd Bytes | Entière | 100 |
| Init_Win_bytes_backward | Entière, sentinelle -1 | 100 |
| Bwd Packet Length Max | Entière | 100 |
| Fwd Packet Length Std | Continue | 55,00 |
| Bwd IAT Max | Entière | 100 |
| Bwd IAT Mean | Continue | 71,45 |
| Bwd Packet Length Std | Continue | 62,98 |
| Bwd IAT Total | Entière | 100 |
| Destination Port | Entière bornée | 100 |
| Total Backward Packets | Entière | 100 |
| Subflow Bwd Packets | Entière | 100 |
| Bwd IAT Std | Continue | 66,51 |
| Subflow Fwd Packets | Entière | 100 |
| Total Fwd Packets | Entière | 100 |
| Init_Win_bytes_forward | Entière, sentinelle -1 | 100 |
| Fwd IAT Min | Entière | 100 |
| act_data_pkt_fwd | Entière | 100 |
| Bwd IAT Min | Entière | 100 |
| min_seg_size_forward | Entière | 100 |
| Flow IAT Min | Continue, sentinelle -1 non résolue | 100 |
| Idle Max | Continue | 100 |
| Idle Mean | Continue | 95,48 |
| Idle Min | Continue | 100 |
| Active Max | Continue | 100 |
| Active Mean | Continue | 92,27 |
| Fwd Packet Length Min | Entière | 100 |
| Active Min | Continue | 100 |
| Min Packet Length | Entière | 100 |
| Bwd Packet Length Min | Entière | 100 |
| Down/Up Ratio | Entière selon cette lignée CICFlowMeter | 100 |
| Idle Std | Continue | 90,46 |
| Active Std | Continue | 90,13 |
| SYN Flag Count | Entière/binaire | 100 |
| Fwd PSH Flags | Entière/binaire | 100 |
| PSH Flag Count | Entière/binaire | 100 |
| URG Flag Count | Entière/binaire | 100 |

**Cardinalité et concentrations observées sur échantillons équilibrés par classe :** les quatre indicateurs de drapeaux sont binaires dans l’échantillon (2 modalités); `Down/Up Ratio` présente 7 modalités dans l’échantillon de 300 par classe; `Fwd Packet Length Min` en présente 51 et `Min Packet Length` 48. Ces dernières variables ont une masse à zéro élevée (environ 78–80 % dans l’échantillon contrôlé). Des exemples de compteurs à support plus étendu dans ce même échantillon comprennent `Flow Duration` (3 096 valeurs distinctes sur 3 600 lignes) et `Fwd IAT Max` (2 180); ces nombres sont des cardinalités d’échantillon, donc des bornes inférieures, pas des cardinalités exactes de la population. Les classes diffèrent fortement par la masse de zéro et la modalité dominante pour plusieurs longueurs minimales et drapeaux. Les fréquences complètes par valeur et par classe restent à établir dans une table dédiée avant de choisir des têtes discrètes.

### Conséquences pour la représentation

- Un seul mécanisme d’arrondi pour toutes les features n’est pas adapté : il altérerait les taux, moyennes, écarts-types et variances continus. À l’inverse, des sorties toutes continues ne respectent pas les compteurs, ports et drapeaux.
- Une transformation monotone train-only (par exemple asinh ou log1p signé lorsque le support le permet) peut réduire l’asymétrie et les échelles, mais ne quantifie pas les variables. Elle doit préserver explicitement les masses en zéro et les sentinelles; les queues et corrélations doivent être contrôlées après inversion.
- Une tête catégorielle/Gumbel ou softmax est adaptée aux petites cardinalités (drapeaux), mais pas aux ports ni aux compteurs à milliers de modalités : softmax volumineux et concentration artificielle sont des risques.
- Une sortie à arrondi straight-through impose un entier en avant mais utilise un gradient biaisé; elle peut créer des plateaux, des oscillations ou une perte de diversité. Elle est à comparer seulement sur les features entières et avec contrôles de marginales.
- Des têtes hybrides (zéro/présence + valeur positive transformée; ou logits sur classes/bins) peuvent représenter les atomes et les queues, mais risquent de déformer les dépendances conditionnelles si entraînées séparément.

## 3. Relations structurelles min/moyenne/max

Huit triplets sont suivis dans le validateur : Forward Packet Length, Backward Packet Length, Packet Length global, Fwd IAT, Bwd IAT, Flow IAT, Active et Idle. Sur les partitions réelles auditées, aucun ordre min ≤ moyenne ≤ max n’est violé. Pour `Flow IAT Min`, le bas de la relation est masqué uniquement sur les lignes où la valeur est la sentinelle `-1`; moyenne ≤ maximum reste actif.

Les dépendances statistiques sont réelles, mais leur force varie par classe. Sur les échantillons équilibrés déjà examinés, les corrélations de rang min/moyenne vont approximativement de -0,96 à 1 pour certains triplets de longueur; moyenne/max d’environ 0,23 à 1. Pour les IAT, les plages observées sont également hétérogènes selon classe (min/moyenne jusqu’à environ -0,73; moyenne/max de 0,54–0,67 à 1 selon le triplet). Une corrélation positive universelle entre les colonnes ne doit donc pas être supposée.

La fréquence des égalités indique un atome important sur les écarts :

| Triplet / groupe | Part échantillonnée où les deux écarts sont nuls | Médianes indicatives des écarts | Implication |
|---|---:|---|---|
| Forward Packet Length | ~43 % | 8,5 puis 11 | Modéliser l’égalité et les écarts positifs. |
| Backward Packet Length | ~51,6 % | proches de 0 | Fort atome d’égalité; softplus seul inadéquat. |
| Packet Length global | ~25,8 % | 14 puis 22,44 | Écarts variables, conditionnels à la classe. |
| Fwd IAT | ~31,3 % | 519 580 puis 1 932 400 | Transformations d’échelle nécessaires; fortes queues. |
| Bwd IAT | ~49,1 % | 962,8 puis 3 160,3 | Grand atome nul et échelle hétérogène. |
| Active | ~94,1 % | proches de 0 | Écarts presque toujours nuls sur cet échantillon. |
| Idle | ~88 % | proches de 0 | Écarts presque toujours nuls sur cet échantillon. |
| Flow IAT | ~21,1 % | 392 520 puis 2 547 300 | Sentinelle du minimum à séparer; queues fortes. |

Ces taux sont descriptifs de l’échantillon d’audit et ne remplacent pas des fréquences exactes sur l’intégralité native par classe. Générer `minimum` puis deux `softplus(delta)` garantit un ordre strict, mais détruit les égalités; générer des gaps avec une masse atomique en zéro et une branche positive est plus compatible, au prix d’une complexité supplémentaire et d’un risque de dépendances mal apprises. Une paramétrisation jointe et conditionnée par classe est nécessaire. La sentinelle Flow IAT Min doit avoir un mécanisme distinct et rester une décision ouverte.

## 4. Comparaison conceptuelle des stratégies

| Stratégie | Avantages | Limites et risques | Rôle proposé |
|---|---|---|---|
| A : MLP continu, sorties actuelles | Simple, différentiable, baseline comparable; peut représenter des marges continues riches. | Ne garantit ni intégralité, ni support, ni bornes; pilote très sous-entraîné, donc insuffisant pour juger le plafond du MLP. | Conserver comme référence expérimentale. |
| Transformation robuste des continues | Réduit l’asymétrie et les écarts d’échelle; inverse monotone; facilite l’optimisation. | Ne quantifie rien; les queues, zéros et valeurs atypiques peuvent être déformés; paramètres exclusivement train_fit. | Tester comme variante isolée. |
| Têtes discrètes pour petites cardinalités | Sorties exactement valides pour drapeaux et catégories de support faible; différentiables par logits/Gumbel. | Pour classes rares, peut ignorer des modalités; Gumbel ajoute bruit et biais; cardinalité haute impraticable. | Priorité aux drapeaux binaires, après audit de leurs modalités. |
| Arrondi/quantification straight-through | Support entier exact en sortie et coût de code modéré. | Gradient approximatif, risque d’instabilité/plateaux; bins uniformes inadaptés aux supports très asymétriques. | Comparaison limitée aux compteurs sélectionnés, sans post-traitement caché. |
| Têtes hybrides zéro-inflation + valeur conditionnelle | Modélise une masse en zéro et une valeur continue/entière conditionnelle; adaptée aux minima et aux IAT. | Deux mécanismes peuvent perdre la dépendance entre activation et valeur; classes minoritaires difficiles. | Variante de représentation ciblée pour features à atome dominant. |
| Triplets ordonnés avec gaps à masse en zéro | Garantit l’ordre par construction et peut modéliser égalités + gaps positifs. | Marginales induites différentes; corrélations classe-dépendantes; branche sentinelle Flow IAT supplémentaire. | Ablation ciblée sur triplets, jamais remplacement global sans comparaison. |
| Convolutif 8×8 | Teste l’hypothèse d’une représentation matricielle. | L’arrangement des features est un encodage sans voisinage physique; peut imposer de fausses localités. | Ablation optionnelle après stabilisation de la représentation tabulaire. |

Les modèles B et C sont des axes d’objectif/conditionnement. Il est plus interprétable de comparer d’abord des changements de représentation en maintenant fixe le conditionnement, puis d’ajouter les pénalités B et le renforcement rare C. Une complexité supérieure n’est pas une preuve de meilleure fidélité.

## 5. Recommandation et ordre expérimental

1. **Provenance des négatifs :** établir, à partir des CSV sources train et de leurs métadonnées de capture/versions, si les valeurs extrêmes sont des artefacts ou sentinelles. Conserver les valeurs préparées inchangées pendant cette vérification. Aucun nouveau sentinel ni filtre sans preuve documentée.
2. **Table exacte des supports :** calculer sur train_fit uniquement, puis valider descriptivement sur train_monitor, les cardinalités et fréquences natives des 61 variables et des modalités par classe. Distinguer précision numérique d’égalité (tolérance explicitement définie) et valeur native exacte. Inclure une mesure de masse zéro et les quantiles/tails.
3. **Transformations continues :** tester d’abord une transformation train-fit-only sur les 28 variables déclarées continues, avec encodeur/décodeur testé pour inversion et conservation des ordres/masses à zéro. Aucune correction en post-génération.
4. **Discrètes par famille :** tester en petite ablation les têtes catégorielles sur drapeaux; comparer une sortie quantifiée straight-through et une tête ordinale/binnée pour compteurs sélectionnés à grande cardinalité. Rapporter support, marginales, corrélations, diversité, exact duplicates et gradients.
5. **Triplets :** comparer MLP standard contre représentation (minimum, présence de gap nul, gaps positifs) par groupes, d’abord sur groupes de longueurs puis IAT. Flow IAT Min utilise explicitement une branche sentinelle testée séparément. Vérifier par classe que les marges des trois features restent proches du réel.
6. **Séquence de modèles :** préserver A comme baseline; comparer chaque variante par un protocole court train-only vérifié, puis B pénalisé avec paramètres activables, puis C conditionné rare. Il faut des mises à jour suffisantes pour juger l’apprentissage, ce que le pilote de 15 pas n’apporte pas. Ne pas interpréter une baisse de violations seule comme une amélioration si marginales/diversité se dégradent.

### Tests minimaux par modification

- Unittests de support natif : valeurs entières, drapeaux dans {0,1}, bornes de port, sentinelles admises; conserver des exemples invalides qui doivent échouer.
- Test d’inversion de transformation sur données synthétiques de test unitaire et sur un échantillon train-only; erreur numérique documentée.
- Tests de triplets avec égalités, écarts positifs, négatifs entrants et sentinel; ordre garanti avant la validation, sans arrondi ou clipping silencieux.
- Test des gradients : pertes/gradients finis, normes par tête et cosinus avec adversarial sur plusieurs lots et classes.
- Comparaison holdout train_monitor : KS/quantiles par feature et classe, corrélations, taux de zéro, taux de contrainte, diversité et doublons exacts. Aucun accès au test final.

## Conclusion et modifications proposées

Les résultats justifient de **proposer**, sans encore les appliquer :

- une enquête de provenance ciblée sur les 205/17 lignes négatives et les 2 308 sentinelles Flow IAT Min, sans suppression ni transformation;
- un audit natif versionné des cardinalités et distributions par classe des 61 features;
- une variante de transformation robuste pour continues, fit exclusivement sur `train_fit`;
- des sorties dédiées aux variables discrètes (drapeaux catégoriels; quantification/ordinale comparée pour compteurs) et une représentation mixte des masses en zéro;
- une ablation séparée de triplets à gaps avec atome nul, sentinelle Flow IAT Min isolée;
- ensuite seulement, comparer ces variantes à A/B/C dans un protocole reproductible avec le même train et train_monitor, sans toucher au test.

Limite importante : le présent rapport ne fournit pas encore la cardinalité exacte et la fréquence de chaque modalité des 61 features; les cardinalités citées sont des observations d’échantillon. Cette table exacte doit précéder le choix final des têtes discrètes. Aucune modification de données, contrainte, script, modèle ou checkpoint n’a été appliquée. Aucun entraînement ou échantillonnage génératif n’a été lancé. **J’attends votre autorisation avant d’appliquer l’une de ces modifications.**

## Sources internes

- [Diagnostic invalid samples A/B/C 61D](diagnostic_invalid_samples_abc_61d.md)
- [Audit des règles du validateur par contrainte](../results/tables/diagnostic_invalid_samples_abc_61d_constraint_counts.csv)
- [Distributions descriptives déjà calculées](../results/tables/diagnostic_invalid_samples_abc_61d_feature_distributions.csv)
- [Schéma proposé de contraintes v2.2](../configs/plausibility_constraints_v2_2_proposed.json)
- [Paramètres du scaler fit-only](../data/splits/model_b_v2_preprocessing_parameters.json)
