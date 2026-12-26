# Calibration des pénalités de B v2

**Décision : `NOT_READY`**  
**Date :** 11 décembre 2026. Cette étude n’a effectué aucun entraînement.

## Protocole

- Source unique : `data/processed/model_b_v2/train_fit.csv`; parcours complet de 1 589 039 lignes pour l’audit des compteurs. Aucun `test.csv` lu.
- Huit lots stratifiés indépendants, 120 lignes chacun : 10 exemples par classe sur 12 classes, soit 960 lignes distinctes. Seeds des lots : 20261211, 20261312, 20261413, 20261514, 20261615, 20261716, 20261817, 20261918.
- Générateur et critique initialisés une fois avec seed 7001; bruit et interpolation du gradient penalty fixés par seed de lot. Tau=0.1, gradient floor entier=0.1, lambda-GP=10.
- Calculs avant/arrière avec `autograd.grad`; aucun optimiseur créé, aucun pas de mise à jour. Les sorties du générateur sont uniquement des tenseurs transitoires en mémoire pour les probes, sans export ni usage en évaluation.
- Les poids de sensibilité ne changent qu’une famille à la fois, les autres restant à 1. Une mesure jointe supplémentaire utilise intégralité=0.1 et compteurs=0.5.
- Aucun checkpoint ni donnée source modifié. Les SHA-256 A0 et B v1 restent ceux enregistrés lors de la validation précédente.

## Résultats par famille

Valeurs agrégées sur les huit lots. « Gradient G / adversarial » et le cosinus sont calculés dans les paramètres du générateur; la plage entre crochets donne Q10–Q90. Toutes les losses et normes/grads étaient finies dans les huit lots.

| Famille | Loss non pondérée médiane (moyenne ± écart-type) | Ratio gradient G médian [Q10–Q90] | Cosinus G médian |
|---|---:|---:|---:|
| Non-négativité | 0.02135 (0.02137 ± 0.00074) | 1.185 [1.171–1.244] | -0.171 |
| Intégralité | 0.17860 (0.17841 ± 0.00225) | 6.699 [6.620–6.834] | -0.144 |
| Bornes | 0.00385 (0.00409 ± 0.00053) | 1.197 [1.083–1.282] | 0.103 |
| Min ≤ moyenne ≤ max | 0.02105 (0.02131 ± 0.00121) | 2.382 [2.241–2.418] | 0.016 |
| Bornes supérieures des compteurs | 0.00102 (0.00100 ± 0.00043) | 0.417 [0.285–0.609] | 0.011 |

Normes output et générateur, ratios output et cosinus dans les deux espaces :

| Famille | Loss médiane | Grad output L2 | Grad G L2 | Ratio output | Cos output | Cos G |
|---|---:|---:|---:|---:|---:|---:|
| Non-négativité | 0.02135 | 0.003449 | 0.29899 | 1.142 | -0.077 | -0.171 |
| Intégralité | 0.17860 | 0.035869 | 1.69632 | 11.943 | 0.003 | -0.144 |
| Bornes | 0.00385 | 0.004471 | 0.29760 | 1.492 | 0.028 | 0.103 |
| Min/moyenne/max | 0.02105 | 0.007230 | 0.59206 | 2.405 | -0.062 | 0.016 |
| Compteurs | 0.00102 | 0.002804 | 0.10337 | 0.932 | -0.003 | 0.011 |

Les distributions complètes par lot, famille et mesure sont dans le CSV. Le JSON d’agrégats contient moyenne, écart-type, médiane et quantiles Q10/Q25/Q50/Q75/Q90 pour chaque mesure.

## Sensibilité des poids

Ratios de gradients familiaux pondérés; cosinus d’une famille positive inchangé par une simple multiplication de son poids. Les losses pondérées restent strictement positives pour toutes les valeurs testées.

| Famille | Poids | Loss pondérée médiane | Ratio G pondéré médian |
|---|---:|---:|---:|
| Intégralité | 1.0 | 0.17860 | 6.699 |
|  | 0.5 | 0.08930 | 3.350 |
|  | 0.2 | 0.03572 | 1.340 |
|  | 0.1 | 0.01786 | 0.670 |
| Compteurs | 1.0 | 0.001017 | 0.417 |
|  | 0.5 | 0.000509 | 0.208 |
|  | 0.2 | 0.000203 | 0.083 |
|  | 0.1 | 0.000102 | 0.042 |
|  | 0.05 | 0.000051 | 0.021 |

À 0.1, l’intégralité garde un gradient G médian à 0.670× l’adversarial et une loss médiane de 0.01786 : le signal reste présent, tout en réduisant le ratio initial de 6.699×. À 0.2 ou moins pour les compteurs, le ratio G médian passe sous 0.1×; ces poids risquent de rendre cette pénalité trop faible. 0.5 garde un ratio médian de 0.208× (Q10=0.142×).

Pour la combinaison candidate intégralité=0.1 et compteurs=0.5, avec les autres familles à 1, le ratio du gradient G total face à l’adversarial est **3.188×** (Q10–Q90 : 3.118–3.215); cosinus médian 0.272. Cette somme reste élevée : les familles non modifiées, en particulier l’ordre, contribuent encore. Les cosinus des familles proches de zéro indiquent aussi des directions de gradient largement différentes. Les poids proposés ne sont donc pas un équilibrage global validé.

## Audit des règles de compteurs

Sur les **1 589 039 lignes train-fit**, les quatre inégalités candidates ont zéro dépassement, zéro dépassement par classe (12 classes) et zéro ligne où la borne supérieure est nulle :

- Directionnelle : `Fwd PSH Flags ≤ Total Fwd Packets`.
- Globales : `SYN Flag Count`, `PSH Flag Count` et `URG Flag Count ≤ Total Fwd Packets + Total Backward Packets`.

Ce contrôle montre la conformité empirique sur le train-fit audité; il ne prouve pas la validité sémantique universelle des relations. Elles restent des règles proposées et ne doivent pas être promues comme contraintes dures sans confirmation de leur définition et portée.

## Anomalie bloquante du contrôle réel

Le valideur strict actuel marque **960/960 lignes réelles échantillonnées** invalides. Les règles les plus fréquentes incluent l’intégralité de Fwd/Bwd Header Length et de `min_seg_size_forward` (960/960 chacune), Destination Port (905/960), ainsi que des relations min/moyenne/max, notamment Idle (839/960). Le contrôle de compteur seul reste à zéro violation.

Les valeurs natives reconstruites montrent des écarts proches d’entiers : par exemple Fwd Header Length=19.99909, Destination Port=21.00016, `min_seg_size_forward`=20.00005 et Subflow Bwd Bytes=-0.000176. Cela suggère une perte de précision lors de l’inversion de la normalisation déjà présente dans le train préparé, mais les violations d’ordre et les sentinelles négatives non reconnues doivent être analysées séparément. Je n’ai ni arrondi ni corrigé ces lignes, et je n’ai pas changé le validateur ou les sentinelles. Le précédent monitor de 120 lignes à zéro violation n’est donc pas représentatif de ces lots plus larges.

Tant que ce décalage entre le monitor précédent et l’échantillon aléatoire strict n’est pas expliqué, les ratios de pénalité sur les données réelles et les violations observées ne sont pas un critère fiable pour autoriser l’entraînement.

## Poids candidats et limites

Configuration candidate distincte : intégralité **0.1**, bornes supérieures des compteurs **0.5**, autres familles **1.0**. Ce sont des valeurs provisoires pour la prochaine revue, pas des valeurs finales. Le poids 0.1 conserve un signal d’intégralité mesurable; 0.5 évite de réduire davantage une famille déjà moins forte que l’adversarial. L’audit réel sans dépassement soutient la compatibilité observée des bornes mais ne justifie pas seul leur poids ni leur promotion en règles dures.

Limites : une seule initialisation (seed 7001), huit lots provenant du même train-fit, un seul critic/générateur non entraîné, et aucune mesure de convergence ou qualité d’échantillons entraînés. Le ratio initial 18.61× observé sur le smoke précédent n’est pas reproduit pour les compteurs dans ce protocole; l’intégralité reste forte. La taille de lot, l’initialisation et l’échantillonnage peuvent donc changer les diagnostics.

**Décision finale : `NOT_READY`.** Avant tout entraînement, il faut expliquer les échecs du validateur sur l’échantillon réel train-fit, corriger ou documenter la précision de reconversion sans altérer les données brutes, puis refaire cette calibration. Une revue sémantique distincte des règles de compteurs reste nécessaire.
