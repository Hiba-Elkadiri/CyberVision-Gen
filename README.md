# CyberVision Gen

Synthèse de matrices de caractéristiques d'intrusion par **WGAN-GP conditionnel** (Fiche 11), pour augmenter les classes d'attaques rares de CIC-IDS2017.

**Rapport complet : [reports/RAPPORT_FINAL_FICHE11.md](reports/RAPPORT_FINAL_FICHE11.md)** · Commandes : [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md)

## Modèles

Trois modèles entraînés depuis zéro (12 000 mises à jour du générateur, CPU), sur 61 variables représentables en matrice 8×8 avec 3 cellules de remplissage masquées.

| Modèle | Principe |
|---|---|
| A | WGAN-GP conditionnel standard, comparé à SMOTE |
| B | A + pénalités de plausibilité : non-négativité, entiers, min ≤ moyenne ≤ max, drapeaux binaires, cohérence des totaux |
| C | A + conditionnement renforcé des classes rares |

## Résultats

Test composé uniquement de flux réels (756 695), moyenne de 3 graines de classifieurs :

| | Réel seul | + SMOTE | + A | + B | + C |
|---|---:|---:|---:|---:|---:|
| F1 macro, Random Forest | 0,808 | 0,795 | 0,810 | **0,813** | 0,811 |
| Rappel des classes rares, Random Forest | 0,700 | 0,703 | 0,725 | **0,729** | 0,710 |
| F1 macro, MLP | 0,757 | 0,760 | 0,761 | **0,764** | 0,761 |
| Lignes synthétiques invalides | – | 6,8 % | 54,2 % | 21,0 % | 53,5 % |
| Diversité (couverture) | – | 0,96 | 0,52 | 0,39 | 0,40 |

- B dépasse SMOTE avec Random Forest sur les 3 graines ; les écarts de F1 du MLP ne sont pas concluants.
- Le gain de B sur le réel seul est faible et vient surtout d'un échange entre Web Brute Force et XSS : il disparaît si on fusionne ces deux classes.
- SMOTE reste plus fidèle aux données réelles et plus diversifié que les trois GAN.
- Aucune ligne générée évaluée ne copie exactement le train.

![Matrices 8×8 réelles et synthétiques](results/final/figures/matrices_8x8.png)

## Protocole

- Doublons retirés avant la partition ; classes de moins de 50 flux exclues (Heartbleed, Infiltration, Web SQL Injection).
- Partition 70/30 dans l'ordre des lignes, par fichier source × classe.
- Échelles et quantiles ajustés sur `train_fit` ; choix des modèles sur `train_monitor`.
- Test ouvert une seule fois dans l'étude finale, après gel SHA-256 des modèles.

**Limites :** les CSV n'ont pas d'horodatage, donc la chronologie n'est pas vérifiable ; le test avait déjà servi à une baseline antérieure ; une seule graine d'entraînement par GAN.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/final/` | pipeline final : données, modèles, entraînement, qualité, classifieurs, livrables |
| `src/data/` | nettoyage, dédoublonnage, partitions |
| `models/final/` | modèles A, B, C, essais intermédiaires et ablation MLP/CNN |
| `results/final/` | tableaux, figures, exemples 8×8, courbes d'entraînement |
| `reports/` | rapport final et rapports d'étape |
| `tests/` | tests automatiques |

Les autres modules de `src/`, `models/` et `results/` sont les expériences antérieures, conservées comme historique.

**Absents du dépôt** (trop volumineux) : données CIC-IDS2017 brutes et préparées, caches et classifieurs finaux. RUN_INSTRUCTIONS.md explique comment les régénérer.

## Équipe

- Hiba El Kadiri
- Asmae Ezzandaouy
- Classe : 5IIR – IADATA – G4
