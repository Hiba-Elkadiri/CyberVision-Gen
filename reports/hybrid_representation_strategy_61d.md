# Stratégie de représentations hybrides — CyberVision Gen (61D)

**Statut : conception uniquement — 19 décembre 2026.** Aucun modèle, script, donnée, checkpoint ou règle de validation n’a été modifié. Aucun entraînement ni aucune génération n’a été lancé. `test.csv` n’a pas été lu.

## 1. Base factuelle et limites

Les fréquences et statistiques ci-dessous reprennent l’audit exact de `train_fit` (1 589 039 lignes); `train_monitor` (176 560 lignes) sert uniquement de contrôle descriptif. Les détails par classe et partition sont dans `results/tables/feature_support_by_class_61d.csv`; les triplets sont dans `results/tables/triplet_statistics_exact_61d.csv`. Ce document ne recalcule pas les données.

La cardinalité est celle du support stocké standardisé en float64; le rapport d’audit établit que le scaler est bijectif sur les valeurs observées et donne les statistiques natives reconstruites. Zéros, intégralité et extrêmes sont rapportés en unités natives avec les tolérances de l’audit. Les négatifs restent inclus. Quelques nombres presque nuls après inversion peuvent être des résidus d’arrondi, comme documenté par l’audit.

Les pilotes rapportés (3 epochs et 15 mises à jour générateur) ont donné 100 % de sorties monitor invalides pour A/B/C. C’est une raison d’étudier la représentation, mais cela ne prouve pas qu’elle soit l’unique cause : la durée d’apprentissage et l’optimisation sont des explications concurrentes. Aucun des pilotes n’est interprété comme une convergence scientifique.

## 2. Classification complète des 61 features

Chaque feature figure une seule fois dans le tableau. « Zéro élevé » désigne au moins 50 % de zéros selon l’audit exact; `Down/Up Ratio` est signalé à part car son taux exact est d’environ 40,45 %, inférieur à ce seuil. Les `-1` sont des modalités candidates sans sémantique confirmée. `min_seg_size_forward` a un support observé réduit, mais ses anomalies négatives extrêmes rendent une catégorisation naïve inadaptée.

| Feature | Cardinalité* | Zéros % | Entières % | Négatifs | Valeur -1 | Min | Médiane | Max | Propriétés | Représentation envisagée |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Active Max | 237 550 | 74.485 | 100 | 0 | 0 | 1.16e-10 | 1.16e-10 | 1.07e+08 | continu, zéro élevé, triplet Active | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Active Mean | 254 926 | 74.485 | 92.268 | 0 | 0 | 4.37e-11 | 4.37e-11 | 1.07e+08 | continu, zéro élevé, triplet Active | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Active Min | 142 661 | 74.485 | 100 | 0 | 0 | 5.82e-11 | 5.82e-11 | 1.07e+08 | continu, zéro élevé, triplet Active | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Active Std | 155 471 | 90.099 | 90.121 | 0 | 0 | 2.91e-11 | 2.91e-11 | 7.42e+07 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Average Packet Size | 176 069 | 9.007 | 38.247 | 0 | 0 | -2.84e-14 | 88.5 | 3 558 | continu | Continu; transformation robuste si queues lourdes |
| Bwd Header Length | 3 489 | 13.994 | 100 | 22 | 0 | -1.07e+09 | 40 | 5.84e+06 | entier haute cardinalité, négatifs atypiques | Entier signé observé; conserver négatifs atypiques |
| Bwd IAT Max | 293 871 | 41.186 | 100 | 0 | 0 | 1.86e-09 | 4 | 1.2e+08 | entier haute cardinalité, triplet Bwd IAT | Entier haute cardinalité; quantification compacte candidate |
| Bwd IAT Mean | 512 942 | 41.186 | 71.443 | 0 | 0 | 4.66e-10 | 4 | 1.2e+08 | continu, triplet Bwd IAT | Continu; transformation robuste si queues lourdes |
| Bwd IAT Min | 53 191 | 41.676 | 100 | 0 | 0 | 4.66e-10 | 2 | 1.2e+08 | entier haute cardinalité, triplet Bwd IAT | Entier haute cardinalité; quantification compacte candidate |
| Bwd IAT Std | 526 535 | 62.445 | 66.507 | 0 | 0 | 0 | 0 | 8.44e+07 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Bwd IAT Total | 330 991 | 41.186 | 100 | 0 | 0 | 0 | 4 | 1.2e+08 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Bwd Packet Length Max | 4 751 | 21.281 | 100 | 0 | 0 | 2.27e-13 | 108 | 19 530 | entier haute cardinalité, triplet Bwd Packet Length | Entier haute cardinalité; quantification compacte candidate |
| Bwd Packet Length Mean | 123 309 | 21.281 | 67.935 | 0 | 0 | 5.68e-14 | 95 | 5 800.5 | continu, triplet Bwd Packet Length | Continu; transformation robuste si queues lourdes |
| Bwd Packet Length Min | 536 | 55.456 | 100 | 0 | 0 | 7.11e-15 | 7.11e-15 | 2 146 | entier haute cardinalité, zéro élevé, triplet Bwd Packet Length | Entier haute cardinalité; quantification compacte candidate |
| Bwd Packet Length Std | 199 430 | 62.371 | 62.971 | 0 | 0 | 5.68e-14 | 5.68e-14 | 8 194.66 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Bwd Packets/s | 818 986 | 14.02 | 15.374 | 0 | 0 | 1.82e-12 | 8.793 | 2e+06 | continu | Continu; transformation robuste si queues lourdes |
| Destination Port | 47 510 | 0.073 | 100 | 0 | 0 | 3.64e-12 | 80 | 65 534 | entier haute cardinalité | Entier; port borné 0–65535 à valider empiriquement |
| Down/Up Ratio | 23 | 40.445 | 100 | 0 | 0 | 0 | 1 | 156 | discret faible support | Entier discret, cardinalité 23 (0–156); tête ordinale/quantifiée candidate |
| Flow Bytes/s | 1.1e+06 | 8.992 | 14.05 | 45 | 0 | -2.61e+08 | 3 050.069 | 2.07e+09 | continu, négatifs atypiques | Continu signé; préserver négatifs, asinh bijective candidate |
| Flow Duration | 790 277 | 0.061 | 100 | 64 | 61 | -12 | 77 206 | 1.2e+08 | entier haute cardinalité, négatifs atypiques | Entier signé observé; conserver négatifs atypiques |
| Flow IAT Max | 452 194 | 0.061 | 100 | 64 | 61 | -12 | 60 754 | 1.2e+08 | continu, négatifs atypiques, triplet Flow IAT | Continu signé; préserver négatifs, asinh bijective candidate |
| Flow IAT Mean | 853 248 | 0.061 | 45.874 | 64 | 61 | -12 | 30 642.091 | 1.2e+08 | continu, négatifs atypiques, triplet Flow IAT | Continu signé; préserver négatifs, asinh bijective candidate |
| Flow IAT Min | 109 428 | 3.043 | 100 | 2 185 | 2 079 | -14 | 4 | 1.2e+08 | continu, négatifs atypiques, -1 candidat non confirmé, triplet Flow IAT | Continu signé; -1 candidat séparé, sens non confirmé |
| Flow IAT Std | 718 921 | 31.448 | 41.939 | 0 | 0 | 4.66e-10 | 14 458.904 | 8.48e+07 | continu | Continu; transformation robuste si queues lourdes |
| Flow Packets/s | 906 105 | 0 | 4.157 | 64 | 0 | -2e+06 | 54.042 | 4e+06 | continu, négatifs atypiques | Continu signé; préserver négatifs, asinh bijective candidate |
| Fwd Header Length | 3 320 | 0.075 | 100 | 30 | 0 | -3.22e+10 | 64 | 4.64e+06 | entier haute cardinalité, négatifs atypiques | Entier signé observé; conserver négatifs atypiques |
| Fwd IAT Max | 346 365 | 23.48 | 100 | 0 | 0 | 3.73e-09 | 704 | 1.2e+08 | entier haute cardinalité, triplet Fwd IAT | Entier haute cardinalité; quantification compacte candidate |
| Fwd IAT Mean | 560 769 | 23.48 | 69.768 | 0 | 0 | 9.31e-10 | 429.5 | 1.2e+08 | continu, triplet Fwd IAT | Continu; transformation robuste si queues lourdes |
| Fwd IAT Min | 90 047 | 24.791 | 100 | 10 | 8 | -12 | 3 | 1.2e+08 | entier haute cardinalité, négatifs atypiques, triplet Fwd IAT | Entier signé observé; conserver négatifs atypiques |
| Fwd IAT Std | 520 366 | 53.209 | 62.684 | 0 | 0 | 4.66e-10 | 4.66e-10 | 8.46e+07 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Fwd IAT Total | 389 500 | 23.48 | 100 | 0 | 0 | 3.73e-09 | 782 | 1.2e+08 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Fwd PSH Flags | 2 | 93.986 | 100 | 0 | 0 | 2.78e-17 | 2.78e-17 | 1 | binaire, zéro élevé | Binaire {0,1}; logit Bernoulli à tester |
| Fwd Packet Length Max | 5 014 | 10.901 | 100 | 0 | 0 | 0 | 45 | 24 820 | entier haute cardinalité, triplet Fwd Packet Length | Entier haute cardinalité; quantification compacte candidate |
| Fwd Packet Length Mean | 84 767 | 10.901 | 62.201 | 0 | 0 | 1.42e-14 | 40 | 5 940.857 | continu, triplet Fwd Packet Length | Continu; transformation robuste si queues lourdes |
| Fwd Packet Length Min | 315 | 51.24 | 100 | 0 | 0 | 7.11e-15 | 7.11e-15 | 2 325 | entier haute cardinalité, zéro élevé, triplet Fwd Packet Length | Entier haute cardinalité; quantification compacte candidate |
| Fwd Packet Length Std | 202 453 | 54.512 | 55.002 | 0 | 0 | 1.42e-14 | 1.42e-14 | 7 125.597 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Fwd Packets/s | 895 325 | 0.065 | 4.104 | 0 | 0 | 1.46e-11 | 27.404 | 3e+06 | continu | Continu; transformation robuste si queues lourdes |
| Idle Max | 117 367 | 74.134 | 100 | 0 | 0 | 3.73e-09 | 3.73e-09 | 1.2e+08 | continu, zéro élevé, triplet Idle | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Idle Mean | 170 625 | 74.134 | 95.474 | 0 | 0 | 5.59e-09 | 5.59e-09 | 1.2e+08 | continu, zéro élevé, triplet Idle | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Idle Min | 172 850 | 74.134 | 100 | 0 | 0 | 3.73e-09 | 3.73e-09 | 1.2e+08 | continu, zéro élevé, triplet Idle | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Idle Std | 151 848 | 89.068 | 90.447 | 0 | 0 | 2.33e-10 | 2.33e-10 | 7.69e+07 | continu, zéro élevé | Continu; masse zéro élevée, branche zéro/magnitude candidate |
| Init_Win_bytes_backward | 10 726 | 8.131 | 100 | 727 740 | 727 740 | -1 | 4.55e-13 | 65 535 | entier haute cardinalité, -1 candidat non confirmé | Entier haute cardinalité; -1 candidat, sens non confirmé |
| Init_Win_bytes_forward | 10 331 | 2.803 | 100 | 509 521 | 509 521 | -1 | 256 | 65 535 | entier haute cardinalité, -1 candidat non confirmé | Entier haute cardinalité; -1 candidat, sens non confirmé |
| Max Packet Length | 5 535 | 9.007 | 100 | 0 | 0 | 2.27e-13 | 116 | 24 820 | entier haute cardinalité, triplet Packet Length | Entier haute cardinalité; quantification compacte candidate |
| Min Packet Length | 196 | 52.121 | 100 | 0 | 0 | 3.55e-15 | 3.55e-15 | 1 359 | entier haute cardinalité, zéro élevé, triplet Packet Length | Entier haute cardinalité; quantification compacte candidate |
| PSH Flag Count | 2 | 64.853 | 100 | 0 | 0 | 0 | 0 | 1 | binaire, zéro élevé | Binaire {0,1}; logit Bernoulli à tester |
| Packet Length Mean | 179 044 | 9.007 | 29.975 | 0 | 0 | 2.84e-14 | 68 | 2 920 | continu, triplet Packet Length | Continu; transformation robuste si queues lourdes |
| Packet Length Std | 325 463 | 19.631 | 19.857 | 0 | 0 | 5.68e-14 | 36.95 | 4 731.522 | continu | Continu; transformation robuste si queues lourdes |
| Packet Length Variance | 320 127 | 19.631 | 27.493 | 0 | 0 | 3.49e-10 | 1 365.333 | 2.24e+07 | continu | Continu; transformation robuste si queues lourdes |
| SYN Flag Count | 2 | 93.986 | 100 | 0 | 0 | 2.78e-17 | 2.78e-17 | 1 | binaire, zéro élevé | Binaire {0,1}; logit Bernoulli à tester |
| Subflow Bwd Bytes | 55 413 | 21.281 | 100 | 0 | 0 | 5.02e-10 | 159 | 6.55e+08 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Subflow Bwd Packets | 1 534 | 13.989 | 100 | 0 | 0 | 8.88e-14 | 2 | 291 922 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Subflow Fwd Bytes | 16 077 | 10.901 | 100 | 0 | 0 | 6.82e-13 | 68 | 2.43e+06 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Subflow Fwd Packets | 1 262 | 0 | 100 | 0 | 0 | 1 | 2 | 219 759 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Total Backward Packets | 1 534 | 13.989 | 100 | 0 | 0 | 8.88e-14 | 2 | 291 922 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Total Fwd Packets | 1 262 | 0 | 100 | 0 | 0 | 1 | 2 | 219 759 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Total Length of Bwd Packets | 55 382 | 21.281 | 100 | 0 | 0 | 4.07e-10 | 159 | 6.55e+08 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| Total Length of Fwd Packets | 16 077 | 10.901 | 100 | 0 | 0 | 1.36e-12 | 68 | 2.43e+06 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| URG Flag Count | 2 | 92.853 | 100 | 0 | 0 | 2.78e-17 | 2.78e-17 | 1 | binaire, zéro élevé | Binaire {0,1}; logit Bernoulli à tester |
| act_data_pkt_fwd | 948 | 31.416 | 100 | 0 | 0 | 6.48e-14 | 1 | 213 557 | entier haute cardinalité | Entier haute cardinalité; quantification compacte candidate |
| min_seg_size_forward | 26 | 0.079 | 100 | 30 | 1 | -5.37e+08 | 20 | 138 | discret faible support, négatifs atypiques | Entier, cardinalité observée 26 contaminée par négatifs extrêmes; signé robuste, support provisoire |

\* Cardinalité du support stocké après mise à l’échelle, bijection du scaler documentée dans l’audit. Elle ne signifie pas que chaque modalité mérite une tête catégorielle.

### Repères sur les flags et les zéros

Les quatre flags ont le support observé {0,1}. Taux de zéro train_fit : SYN Flag Count 93,99 %, Fwd PSH Flags 93,99 %, URG Flag Count 92,85 %, PSH Flag Count 64,85 %. Ces proportions varient selon la classe; une tête binaire ne doit pas être calibrée uniquement sur la fréquence globale.

Les variables avec au moins 50 % de zéros comprennent les flags, Active/Idle (min, moyenne, max et écarts-types), Bwd IAT Std, des écarts-types de longueurs de paquets, les minima de longueurs de paquets et Fwd IAT Std. Une branche zéro-inflation est une hypothèse à tester, pas une contrainte dure. Down/Up Ratio a environ 40,45 % de zéros, pas 50 %.

### Négatifs et sentinelles candidates

Les audits train observent des négatifs dans Flow Duration, les statistiques Flow IAT, Flow Packets/s, Flow Bytes/s, les longueurs d’en-tête Fwd/Bwd, `min_seg_size_forward` et Fwd IAT Min. Les 70 durées négatives coïncident avec des débits Flow négatifs; l’origine de la durée demeure inconnue. Les valeurs d’en-tête très négatives restent inexpliquées. `Flow IAT Min=-1` et `Init_Win_bytes_*=-1` ne sont pas des sentinelles confirmées. La représentation doit conserver les valeurs sans clipping, valeur absolue ni suppression.

## 3. Comparaison des représentations

| Approche | Fonctionnement | Atouts | Limites et risques | Compatibilité Conditional WGAN-GP |
|---|---|---|---|---|
| Sortie continue classique | Une coordonnée réelle par feature, comme la référence actuelle. | Simple, différentiable, faible mémoire. | Entiers et flags fractionnaires; pics de zéro et queues lourdes difficiles; pénalités parfois en conflit avec l’adversarial. | Native, mais le gradient penalty interpole aussi des points hors support. |
| Bernoulli / catégorielle | Logit par flag; Bernoulli relaxé, ou catégorielle pour un petit support. | Modalités exactes en passage avant; fréquences contrôlables. | Tirage discret non différentiable; Gumbel-Softmax/straight-through ajoute biais ou variance; une catégorielle haute cardinalité coûte cher. | Possible par relaxation, mais le GP sur catégories interpolées n’a pas l’interprétation habituelle. |
| Ordinale / quantifiée | Seuils cumulatifs ou intervalles appris sur fit; décodage vers la valeur native. | Conserve l’ordre, limite le nombre de sorties pour des entiers. | Bins peuvent perdre les valeurs rares et extrêmes; seuils doivent être fixés sur fit; une tête ordinale suppose un ordre pertinent. | Logits différentiables; le décodage exact peut nécessiter relaxation/ST ou une évaluation dure séparée. |
| Transformation robuste continue | Par exemple `asinh(x/s)`, avec `s` estimé sur fit; inverse bijective et signe préservé. | Compresse les queues sans imposer une non-négativité; différentiable. | `s` affecte l’optimisation; peut tasser les extrêmes ou réduire la résolution près de zéro; ne garantit pas la validité. | Compatible; le GP opère dans l’espace transformé et doit être interprété dans cet espace. |
| Deux parties zéro / valeur | Gate zéro/non-zéro et tête de valeur conditionnelle; magnitude signée si nécessaire. | Représente une masse ponctuelle à zéro distincte de la partie continue. | Choix dur bloque le gradient; relaxation biaisée; la partie non-zéro peut inclure des négatifs. | Faisable avec relaxation/ST; mesurer gradient et fidélité de sortie dure. |
| Triplet min/moyenne/max conjoint | État d’égalité discret, ancre signée et écarts conditionnels; écart nul autorisé exactement. | Respecte l’ordre et les égalités sans imposer des écarts positifs partout. | Les états diffèrent par classe; états rares peuvent s’effondrer; il faut préserver les marges. | État relaxé puis hard/ST; ancre et écarts restent différentiables. GP traverse des états fractionnaires. |
| Négatifs atypiques | Transformation signée bijective; éventuellement signe et magnitude conditionnelle. | Préserve les observations, n’impose pas un faux domaine positif. | Peut normaliser une anomalie non comprise; un état « outlier » introduit un seuil arbitraire et risque de mémorisation. | Transformation continue compatible; indicateur discret réintroduit les questions du GP mixte. |
| `-1` candidat | Indicateur exact de la valeur -1 et sortie conditionnelle réversible des autres valeurs, pour les seuls champs candidats. | Préserve le pic observé sans lui donner de sens. | Ne tranche pas si -1 est sentinelle ou valeur réelle; risque d’apprendre une particularité d’export. | Relaxation/ST possible; comparer à l’encodage continu signé. |

**Précaution sur le GP.** WGAN-GP classique pénalise le gradient le long d’interpolations continues entre exemples réels et générés. Avec des modalités discrètes ou des choix durs, ces points peuvent être hors-support. Une architecture hybride est compatible côté générateur, mais la régularisation du critic doit faire l’objet d’une ablation explicite. Un GP appliqué uniquement aux coordonnées continues constitue une variante de méthode, pas le WGAN-GP original inchangé.

## 4. Les huit triplets min/moyenne/max

L’audit trouve zéro violation d’ordre dans les huit triplets. Les égalités sont fréquentes, souvent majoritaires dans plusieurs groupes, et varient selon la classe. `train_monitor` sert ici seulement de validation descriptive. Pour Flow IAT, l’audit exclut les `Flow IAT Min=-1` de l’éligibilité de l’égalité côté minimum; ces lignes restent dans les données et cette convention de calcul ne confirme pas une sémantique de sentinelle.

| Partition descriptive | Triplet | N | `-1` candidat exclu du min/mean | min=mean | mean=max | trois égaux | Violations ordre |
|---|---|---:|---:|---:|---:|---:|---:|
| train_fit | Forward Packet Length | 1 589 039 | 0 | 54,51 % | 54,51 % | 54,51 % | 0 |
| train_fit | Backward Packet Length | 1 589 039 | 0 | 62,37 % | 62,37 % | 62,37 % | 0 |
| train_fit | Packet Length | 1 589 039 | 0 | 19,63 % | 19,63 % | 19,63 % | 0 |
| train_fit | Fwd IAT | 1 589 039 | 0 | 53,26 % | 53,26 % | 53,25 % | 0 |
| train_fit | Bwd IAT | 1 589 039 | 0 | 62,59 % | 62,59 % | 62,58 % | 0 |
| train_fit | Flow IAT | 1 589 039 | 2 079 | 31,49 % | 31,49 % | 31,49 % | 0 |
| train_fit | Active | 1 589 039 | 0 | 90,10 % | 90,10 % | 90,10 % | 0 |
| train_fit | Idle | 1 589 039 | 0 | 89,85 % | 91,71 % | 89,74 % | 0 |
| train_monitor | Forward Packet Length | 176 560 | 0 | 54,49 % | 54,49 % | 54,49 % | 0 |
| train_monitor | Backward Packet Length | 176 560 | 0 | 62,41 % | 62,41 % | 62,41 % | 0 |
| train_monitor | Packet Length | 176 560 | 0 | 19,85 % | 19,85 % | 19,85 % | 0 |
| train_monitor | Fwd IAT | 176 560 | 0 | 53,17 % | 53,17 % | 53,16 % | 0 |
| train_monitor | Bwd IAT | 176 560 | 0 | 62,61 % | 62,60 % | 62,60 % | 0 |
| train_monitor | Flow IAT | 176 560 | 229 | 31,53 % | 31,53 % | 31,53 % | 0 |
| train_monitor | Active | 176 560 | 0 | 90,20 % | 90,20 % | 90,20 % | 0 |
| train_monitor | Idle | 176 560 | 0 | 89,96 % | 91,78 % | 89,84 % | 0 |

Les taux d’égalité par classe et les distributions de gaps sont dans le CSV d’audit; les différences entre classes interdisent une probabilité d’égalité globale unique.

**Paramétrisation candidate :** classer l’état conjoint des deux gaps en quatre états : (g1=0,g2=0), (0,>0), (>0,0), (>0,>0). Conditionner cette tête par la classe; produire une ancre `min` signée dans un espace robuste, et les gaps avec une masse ponctuelle nulle plus une composante positive uniquement lorsqu’un gap est non nul. Reconstruire `mean=min+g1`, `max=mean+g2`. Cela préserve égalités exactes en passage avant et l’ordre algébriquement. Comparer à des logits d’égalité indépendants, qui pourraient mal reproduire les quatre états conjoints. Pour Flow IAT, conserver aussi une ablation de valeur `-1` candidate, sans interprétation ni correction.

## 5. Architecture hybride cible (hypothèse à éprouver)

- **Tronc partagé conditionnel** : concaténer le latent `z` et l’embedding de classe `y`, puis utiliser un tronc MLP commun afin de conserver des dépendances entre familles.
- **Têtes spécialisées** : logits Bernoulli pour les quatre flags; têtes ordinales/quantifiées pour les entiers sélectionnés; têtes continues signées transformées pour les variables continues et les entiers non-discrétisés; gate zéro/valeur pour le sous-ensemble retenu; tête groupée pour chaque triplet; indicateur candidat `-1` seulement pour les variables signalées par les audits.
- **Critic global conditionnel** : recevoir toutes les familles conjointement et la classe, avec encodage de catégories si nécessaire. Comparer GP sur l’espace mixte relaxé à une variante qui régularise les coordonnées continues et traite les embeddings séparément. La seconde change explicitement la méthode.
- **Différentiabilité** : softmax relaxé, température et/ou straight-through pour les choix discrets; documenter séparément sortie de calcul relaxée et sortie dure effectivement évaluée. Ne pas masquer les invalidités par une réparation post-génération. La construction des gaps reste différentiable.
- **B** : appliquer les pénalités existantes uniquement aux coordonnées où leur sémantique est défendable; ne pas compter deux fois une contrainte déjà garantie par paramétrisation. Cette mission ne redéfinit aucun poids.
- **C** : étudier le conditionnement rare séparément du changement de représentation pour éviter de confondre les effets.

## 6. Risques et décisions ouvertes

1. Les `-1`, négatifs de durée et anomalies d’en-tête ne sont pas sémantiquement résolus; conserver les valeurs et distinguer contraintes structurelles étayées des moniteurs empiriques.
2. Les têtes catégorielles larges coûtent cher; les bins peuvent effacer les modalités rares/extrêmes. Une tête dense pour un port à grande cardinalité est à éviter sans benchmark.
3. Le GP entre catégories peut contraindre des états fractionnaires irréalisables; toute adaptation doit être mesurée et déclarée.
4. Des têtes indépendantes peuvent dégrader les corrélations; garder un tronc partagé et un critic global à tester.
5. `asinh` compresse les extrêmes; une branche de queue peut les préserver mais accroît le risque de mémorisation.
6. Les petits pilotes n’établissent pas la convergence. Toute comparaison future doit apparier budgets d’updates et graines.

## 7. Références internes utilisées

- `reports/feature_support_exact_audit_61d.md`
- `reports/representation_and_data_quality_investigation_61d.md`
- `reports/negative_values_provenance_investigation_61d.md`
- `reports/negative_values_row_level_provenance_61d.md`
- `results/tables/feature_support_exact_61d.csv`
- `results/tables/feature_support_by_class_61d.csv`
- `results/tables/triplet_statistics_exact_61d.csv`

La stratégie est une proposition seulement. Toute modification du pipeline ou de A/B/C attend une autorisation explicite.
