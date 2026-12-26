# Recalibration B v2.5 après correction de précision

## Décision

**READY_FOR_TRAINING_REVIEW**

La calibration train-only est reproductible; les 960 lignes réelles passent le validateur en float64, tous les probes de gradients sont finis, et les résultats communs à la calibration v4 sont identiques numériquement. Un candidat de poids est documenté pour revue. Ce statut ne déclare pas B v2 prêt et n'autorise pas son entraînement.

## Vérifications préalables

- read_fit_sample_and_audit conserve les observations réelles en NumPy float64 jusqu'à la constitution des lots.
- inverse_train_fit_values est appelé avant toute conversion du lot réel. Il exige un ndarray float64 de forme conforme et rejette explicitement float32.
- Une copie float32 distincte est créée uniquement pour le forward du critic, dont les paramètres MLP sont en float32. Elle n'est jamais utilisée pour inverser le scaler ou valider les observations réelles.
- constraint_validator_v2.py, ses tolérances et le schéma v2.1 sont inchangés. Aucune tolérance n'a été élargie.
- Les paramètres du scaler, train_fit.csv et train_monitor.csv sont inchangés.

## Protocole

La calibration reprend les seeds et la configuration antérieure : seed échantillon 44117; huit seeds de lots 20261211 à 20261918 par pas de 101; seed d'initialisation 7001; huit lots stratifiés indépendants de 120 lignes (10 par classe, 12 classes); tau=0.1; gradient floor entier 0.1; lambda-GP=10. Le bruit est réinitialisé par seed de lot, comme précédemment.

Les probes du générateur, du critic et de la pénalité GP n'emploient que autograd.grad. Aucun optimizer n'est créé. Les sorties internes du générateur servent aux probes de gradients seulement : aucun dataset synthétique n'est assemblé ni exporté.

## Validation des vraies données

Les mêmes 960 observations déterministes ont été reprises. L'inverse du scaler en float64 donne **0/960 ligne invalide**, soit 0 pour chacun des huit lots. Les 12 classes comptent chacune 80 observations dans l'échantillon; aucune violation dure n'est observée dans aucune classe. Le contrôle historique monitor (10 premières lignes par classe) donne **0/120**.

Les quatre bornes candidates de compteurs ont chacune zéro violation empirique dans le scan complet antérieur de train_fit (**1 589 039 lignes**). Elles ne sont pas ajoutées au validateur ni retenues dans la loss candidate. Elles restent indicateurs empiriques uniquement. La sentinelle Flow IAT Min = -1 reste non résolue et inchangée; l'échantillon de 960 n'en contenait aucune.

## Résultats des familles

Statistiques sur les huit lots, poids unitaire, famille prise isolément face au gradient adversarial. Les ratios et cosinus sont rapportés dans l'espace des sorties générées et dans les paramètres du générateur.

| Famille | Loss moyenne (médiane; écart-type) | Ratio sortie moyen | Ratio paramètres moyen (médiane; Q05–Q95) | Cosinus sortie moyen | Cosinus paramètres moyen |
|---|---:|---:|---:|---:|---:|
| Non-négativité | 0.02137 (0.02135; 0.00074) | 1.149 | 1.196 (1.185; 1.169–1.246) | -0.076 | -0.172 |
| Intégralité | 0.17841 (0.17860; 0.00225) | 11.933 | 6.717 (6.699; 6.615–6.852) | 0.005 | -0.148 |
| Bornes | 0.00409 (0.00385; 0.00053) | 1.530 | 1.192 (1.197; 1.072–1.325) | 0.029 | 0.101 |
| Min ≤ moyenne ≤ max | 0.02131 (0.02105; 0.00121) | 2.411 | 2.349 (2.382; 2.218–2.421) | -0.060 | 0.017 |
| Compteurs candidats | 0.001001 (0.001017; 0.000426) | 0.960 | 0.425 (0.417; 0.255–0.621) | -0.004 | 0.017 |

Les familles ont des orientations différentes : l'intégralité et la non-négativité ont une cosine moyenne négative avec l'adversarial dans l'espace des paramètres; l'ordre est presque orthogonal isolément, mais s'aligne fortement sur le gradient de plausibilité combiné lorsqu'il est à poids 1. Cela explique pourquoi on examine les gradients combinés, au lieu de choisir un poids sur le seul ratio individuel.

Toutes les 40 probes par famille sont finies : **0 NaN, 0 Inf**. Les détails par lot, famille, poids et violations réelles par classe sont dans le CSV détaillé. Le JSON fournit moyenne, médiane, écart-type, Q05/Q25/Q75/Q95 par métrique.

## Sensibilité et candidat

- **Intégralité à 0.1** : loss pondérée moyenne **0.01784**; ratio de gradient moyen **1.193** en sortie et **0.672** en paramètres. La pénalité reste mesurable; le poids réduit nettement la dominance non pondérée (ratio paramètres 6.717).
- **Compteurs à 0.5** : loss pondérée moyenne **0.0005003**; ratios **0.480** en sortie et **0.212** en paramètres. Elle reste mesurable, mais demeure désactivée dans la configuration proposée, car les règles sont encore seulement empiriques et leur provenance CICFlowMeter exacte n'est pas confirmée.
- **Ordre** : ratios de gradient pondérés sortie/paramètres : poids 1.0 = 2.411/2.349; 0.5 = 1.205/1.175; 0.2 = 0.482/0.470; 0.1 = 0.241/0.235. Le terme à 0.2 reste non nul.
- **Combinaison conjointe** : avec non-négativité=1, intégralité=0.1, bornes=1, ordre=0.2 et compteurs désactivés, les huit lots donnent un ratio du gradient combiné de **2.630** en sortie et **2.078** dans les paramètres (médianes 2.596 et 2.088; écarts-types 0.079 et 0.054). Les cosinus moyens avec l'adversarial sont respectivement **0.355** et **0.396**. Les gradients combinés restent plus grands que l'adversarial, mais ne sont pas parallèles; aucun seuil universel inférieur à 1 n'est imposé.
- À titre de comparaison, ordre=1 donne en moyenne un ratio combiné paramètres de 3.167 avec compteurs désactivés; à ordre=0.2 il est 2.078. La réduction est mesurée sur les mêmes huit lots.
- Avec compteur=0.5 et ordre=0.2, le ratio paramètres combiné moyen est 2.090, très proche du cas sans compteur (2.078). Cela conforte le maintien du compteur comme indicateur plutôt que terme de loss jusqu'à clarification sémantique.

Le candidat proposé est donc non-négativité=1.0, intégralité=0.1, bornes=1.0, ordre=0.2; les bornes de compteurs restent en audit seulement. Ces valeurs sont candidates à examiner, non des valeurs finales validées en entraînement.

## Comparaison avant/après

La table v4 précédente est conservée. Sur les lignes communes aux deux calibrations, les pertes et mesures de gradients recoupées sont identiques (différence absolue maximale **0** pour les familles, les sensibilités communes et les combinaisons comparables). L'ancien chemin déclarait 960/960 lignes réelles invalides; le nouveau chemin en valide 0/960. La calibration précédente avait la même copie float32 pour le critic : la correction change le chemin d'audit réel, pas les probes du réseau. Les nouvelles sensibilités d'ordre et les grilles conjointes sont des ajouts à v2.5.

## Fichiers créés et empreintes

| Fichier | Rôle | SHA-256 |
|---|---|---|
| configs/model_b_v2_5_experiment_proposed.yaml | Configuration proposée, entraînement/génération désactivés, compteurs en audit seulement | C306026BF655EFC8B08B4E5DF1A857F4F3B2B3C3C3774AA714EB26F9A8AD40E9 |
| results/tables/model_b_v2_5_weight_calibration.csv | 204 enregistrements : probes, sensibilités, joint, compteur/classes | 4DF72A1BBA796FFBFBD23F921B0902CC3D60C32B067853D9C3A4FD54140EB6A1 |
| results/tables/model_b_v2_5_weight_calibration_summary.json | Statistiques agrégées, seeds, comparatif et contrôles de périmètre | A2296012E611EE4530BAD7106D33BF1B88C994373684898AD7686C3199D9B07B |
| results/tables/model_b_v2_5_joint_order_sensitivity.csv | Sensibilité conjointe des poids d'ordre | 794CFE9F7A98263085B220CD113E6B5FF40BB47277A078D88DFE990F8416286A |
| results/tables/model_b_v2_5_joint_counter_order_sensitivity.csv | Sensibilité croisée compteur × ordre | E50858E48C711800D7961BC6158828584C77CF9FA1E7E653F0EC0920FAE109B8 |

Code du chemin d'audit corrigé et des diagnostics : src/training/calibrate_model_b_v2_weights.py, src/training/model_b_v2_components.py, src/training/run_model_b_v2_5_calibration.py et les deux scripts de probes conjoints correspondants. Ils ne créent aucun optimizer et n'effectuent aucun pas de mise à jour. Les checkpoints ne sont ni chargés ni sauvegardés.

## Conclusion et limites

Les résultats sont stables sur huit lots, les données réelles valident correctement en float64, et les poids candidats limitent la contribution entière tout en conservant des termes actifs. La somme des gradients de contraintes reste supérieure au gradient adversarial; le ratio seul n'est pas un critère d'échec, mais ce niveau et les cosinus doivent être surveillés pendant un futur entraînement autorisé. Ces probes sur un modèle initialisé aléatoirement ne démontrent ni stabilité d'entraînement ni qualité des échantillons. Une nouvelle validation de configuration et une autorisation séparée restent nécessaires avant tout entraînement.

**Aucun entraînement lancé; aucun optimiseur créé ou exécuté; aucun checkpoint modifié; aucun dataset synthétique exporté; aucun accès à test.csv; données sources et modèle A0/B v1 inchangés.**

