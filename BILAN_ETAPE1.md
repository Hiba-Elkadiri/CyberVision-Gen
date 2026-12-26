# Bilan d’avancement — CyberVision Gen

## Objectif

Préparer CIC-IDS2017 pour les futures expériences de classification et de génération conditionnelle, en respectant les consignes du projet : limiter les variables à 64, traiter les valeurs invalides, éviter les doublons avant partition et ajuster la normalisation sur le train uniquement.

## Travail réalisé

- Inspection des 8 fichiers CSV : **2 830 743 flux** et 79 colonnes par fichier.
- Suppression globale de **308 381 doublons exacts avant la partition**.
- Exclusion justifiée des classes ayant moins de 50 exemples après dédoublonnage : **Heartbleed (11), Infiltration (36) et Web Attack – SQL Injection (21)**.
- Traitement de **1 358 valeurs manquantes** et **4 376 valeurs infinies**. Les valeurs infinies ont été traitées comme manquantes, puis les valeurs manquantes ont été imputées avec les moyennes calculées sur le train.
- Sélection de **64 variables numériques** par information mutuelle, à partir du train.
- Ajustement du `StandardScaler` sur le train uniquement, puis application des mêmes paramètres au test.
- Production de deux partitions composées de flux réels : **1 765 599 lignes pour le train** et **756 695 pour le test**. Les deux fichiers ont été vérifiés comme finis et la normalisation du train a été contrôlée.

## Partition retenue et limite

La solution la plus fiable avec les fichiers disponibles est d’utiliser leurs noms comme référence de journée et de fenêtre (lundi à vendredi, matin/après-midi), puis de prendre les premiers 70 % et derniers 30 % **dans chaque groupe fichier source × classe**. Cela conserve les classes des deux côtés et exploite la provenance d’origine, contrairement à une séparation par journée entière ou à un tirage aléatoire stratifié.

Les CSV ne contiennent toutefois pas de timestamp par flux. L’ordre chronologique à l’intérieur des fichiers et l’absence de fuite entre flux d’une même session ne sont donc pas vérifiables ; cette réserve figure dans le rapport de préparation.

Certains labels Web Attack contiennent un caractère de remplacement (`�`) dans les fichiers fournis. Ils ont été conservés tels quels et signalés, sans leur attribuer une correction non vérifiée.

## Fichiers produits

- `src/data/inspect_dataset.py` : inspection exploratoire des CSV.
- `src/data/prepare_dataset.py` : nettoyage, dédoublonnage, partition, sélection et normalisation.
- `data/processed/train.csv` et `data/processed/test.csv` : données préparées.
- `data/splits/preparation_report.json` : statistiques et décisions de préparation.
- `data/splits/preprocessing_parameters.json` : variables retenues et paramètres nécessaires à la reconstruction.
- `results/figures/` et `results/tables/` : distributions des classes et liste des variables sélectionnées.

## Tâche 2 — Baseline Random Forest et SMOTE

- Même Random Forest (100 arbres, profondeur maximale 20) entraîné sur deux versions du train ; plafond de 50 000 flux par classe pour limiter les ressources. Le train de départ contient 223 886 lignes ; SMOTE l’équilibre à 600 000 lignes.
- Les deux modèles ont été évalués sur le même test réel complet (**756 695 flux**) ; le test n’a été utilisé ni pour l’échantillonnage ni pour SMOTE.
- SMOTE hors ligne : l’environnement ne permettait pas d’installer `imbalanced-learn`. Une implémentation SMOTE standard locale (5 plus proches voisins et interpolation) a été utilisée ; cela est indiqué dans le protocole.

| Mesure | Réel seul | Réel + SMOTE |
|---|---:|---:|
| Accuracy | 0,9938 | 0,9848 |
| F1 macro | 0,8159 | 0,7973 |
| Rappel macro | 0,8164 | 0,8194 |
| Rappel moyen des 7 classes rares | 0,6946 | 0,7016 |

Sur cette expérience, SMOTE améliore légèrement le rappel moyen des classes rares, mais diminue l’accuracy et le F1 macro. Il ne constitue donc pas une amélioration globale dans cette configuration. Ces résultats sont une baseline à régime réduit, avec une seule graine et des paramètres fixes ; ils ne remplacent pas des essais répétés.

Les résultats détaillés, modèles et matrices de confusion sont enregistrés dans `results/tables/`, `results/figures/` et `models/`.
+
## Finalisation — audit du 19 décembre 2026

La version finale du projet n'est pas encore validée. Les anciens A/B et les expériences RF historiques sont en 64D; ils ne sont pas comparables directement au nouveau profil B v2 61D. Le pipeline 61D est préparé mais les checkpoints A61, B v2.2 et C61 n'ont pas encore été entraînés.

### Correctifs techniques réalisés

- Alignement du validateur et de la loss B v2 sur le schéma v2.2 : les quatre bornes de compteurs sont des audits non bloquants et la pénalité refuse un poids non nul quand ces règles sont audit-only.
- Conservation du chemin d'audit réel en float64 jusqu'à l'inverse du scaler. Une copie float32 séparée est utilisée pour les réseaux.
- Préflight B v2.2 sur 61 variables : 120 lignes monitor réelles sur 120 valides; fixture artificielle de compteur non conforme signalée en audit sans invalider la ligne; pertes et gradients finis.
- Tests v2.2 : 27/27 réussis. Les checkpoints historiques A0 et B v1 sont restés inchangés.
- Préparation d'un pipeline A61/B v2.2/C61, génération, validation train-only, RF 61D et évaluation finale en une lecture du test. Les nouveaux scripts refusent d'écraser les artefacts nommés existants.

### Limites à déclarer

- Matériel disponible lors de l'audit : CPU 8 cœurs, PyTorch CPU, CUDA indisponible, environ 1 Go de RAM libre. La configuration complète A/B/C représente 30 000 mises à jour du critique; aucun benchmark de durée ni entraînement complet n'a été exécuté.
- Le test a déjà servi aux résultats historiques Real-only/SMOTE décrits plus haut. Il n'est donc pas historiquement vierge. Le protocole 61D n'a pas réutilisé le test pendant cette finalisation; le script final ne devra être lancé qu'une fois après gel des expériences.
- Le rappel de plausibilité A0 historique était mauvais (100 % des 1 200 lignes violaient au moins une règle de base). Aucun résultat synthétique 61D A/B/C n'est encore disponible.

### Étapes restantes avant une conclusion

1. Mesurer le débit et la mémoire avec un benchmark court sur train_fit.
2. Entraîner les checkpoints A61, B v2.2 et C61 ou consigner précisément toute limite de ressources.
3. Générer les échantillons et calculer plausibilité stricte, audits de compteurs, KS, corrélations, diversité et doublons.
4. Entraîner les cinq RF en 61D avec conditions identiques et figer leurs empreintes.
5. Lancer une seule fois l'évaluation finale sur le test, en précisant l'historique d'utilisation antérieure du test.
6. Produire les tableaux, matrices de confusion, graphiques et rapport final à partir des sorties observées.

Détail : reports/project_finalization_audit_2026-12-19.md.


## Modèle A — première implémentation et exécution

- Implémentation MLP conditionnelle du générateur et du critique, avec perte Wasserstein et gradient penalty (`λ = 10`).
- Entraînement CPU sur **41 686 flux réels** (plafond de 5 000 par classe), avec lots équilibrés, 40 époques, 5 mises à jour du critique par mise à jour du générateur et graine 42. Seul le train a été utilisé.
- Checkpoint sauvegardé dans `models/model_a_conditional_wgan_gp.pt`; pertes dans `results/tables/model_a_training_history.csv` et graphique dans `results/figures/model_a_training_losses.png`.
- Générés **1 200 exemples conditionnels** (100 par classe conservée), en format standardisé et reconverti aux unités d’origine, dans `data/synthetic/`.

Les pertes et les valeurs générées sont finies, et les échantillons contiennent les 12 labels. Une comparaison préliminaire au train (échantillon réel plafonné à 1 000 lignes par classe, sans consulter le test) donne une distance KS marginale moyenne de **0,499** et un écart de corrélation normalisé de **1,443**. Aucun doublon exact avec le train ni dans les 1 200 exemples synthétiques n’a été détecté. Cependant, **100 % des exemples** enfreignent au moins une contrainte de base testée. Le modèle A est donc techniquement exécutable mais sa qualité statistique et sa plausibilité ne sont pas validées.

Détails : `results/tables/model_a_quality_summary.json`, distances par classe/variable dans `results/tables/model_a_marginal_ks_*.csv`, et violations dans `results/tables/model_a_constraint_violations.csv`. Ces constats doivent guider l’amélioration du modèle avant de revendiquer une utilité des données générées.
