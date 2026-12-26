# CyberVision Gen — Rapport final (Fiche 11)

26 décembre 2026. Tous les chiffres proviennent des fichiers de `results/final/`. Ce rapport remplace, pour les conclusions, `FINAL_PROJECT_REPORT.md` (conservé), qui décrivait des pilotes de 2 à 40 updates.

## 1. Conclusion

- Les trois WGAN-GP conditionnels A, B, C sont entraînés depuis zéro (12 000 mises à jour du générateur, 36 000 du critique, CPU).
- **Utilité** : avec Random Forest, réel + B atteint un F1 macro de 0,813 sur le test, contre 0,808 pour le réel seul et 0,795 pour réel + SMOTE. L'avantage sur SMOTE apparaît sur les 3 graines ; celui sur le réel seul est faible et non systématique.
- **Réserve majeure** : le gain sur le réel seul vient surtout d'un rééquilibrage entre deux classes presque indiscernables, Web Brute Force et XSS. Si on les fusionne (analyse post-hoc), il disparaît (0,872 contre 0,876), alors que l'avantage sur SMOTE demeure (0,872 contre 0,863).
- **Plausibilité** : les pénalités de B ramènent les lignes invalides de 54 % (A) à 21 %.
- **Fidélité** : SMOTE reste plus fidèle et plus diversifié que les trois GAN.

## 2. Données et contrôle des fuites

| Point | État |
|---|---|
| Source | CIC-IDS2017, 8 CSV, 2 830 743 flux ; 308 381 doublons retirés avant partition |
| Classes exclues | Heartbleed (11), Infiltration (36), Web SQL Injection (21) : moins de 50 flux, donc trop peu pour entraîner, valider et tester |
| Partition | 70/30 dans l'ordre des lignes, par fichier × classe ; train = train_fit (1 589 039) + train_monitor (176 560) ; test = 756 695 flux réels |
| Prétraitement | échelle et quantiles ajustés sur train_fit seul ; imputation et sélection de variables ajustées sur train (train_monitor compris) |
| Choix des modèles | train_monitor uniquement |
| Test | ouvert une seule fois dans cette étude, après gel SHA-256 de 41 fichiers (`FREEZE.json`) |
| Lignes du test identiques à une ligne du train (61 variables) | 9 649, soit 1,3 % ; les retirer change le F1 macro de 0,0013 au plus |
| Adresses IP | aucune colonne IP ni horodatage dans les CSV |

Limites : sans horodatage, l'ordre chronologique et la séparation des sessions ne sont pas vérifiables. Le test avait déjà servi à la baseline 64 variables du 11 décembre : il n'est pas historiquement vierge.

## 3. Modèles

- **Représentation commune** : 61 variables transformées en rangs gaussiens, avec retour aux unités natives. Pilote à 800 itérations : KS 0,196 contre 0,406 avec le logarithme signé. Matrice 8×8 = 61 cellules + 3 de remplissage masquées.
- **A** : WGAN-GP MLP conditionnel standard, classes équiprobables.
- **B** : A + pénalités de non-négativité, entiers, min ≤ moyenne ≤ max (8 triplets), drapeaux binaires et 11 identités comptables. Ces identités (longueur = N × moyenne, variance = écart-type², débits = compteurs / durée, etc.) sont vérifiées à au moins 99,97 % sur un échantillon de train_fit.
- **C** : A + suréchantillonnage des classes rares (fréquence^-0,25), condition injectée à chaque couche, classifieur auxiliaire.

La non-négativité et les drapeaux sont presque entièrement garantis par la représentation : dans B, ce sont surtout les pénalités d'ordre et de totaux qui agissent. Les entiers sont arrondis pour tous les modèles (« après typage »). Avant arrondi, 100 % des lignes GAN et 96 % des lignes SMOTE sont invalides, car une sortie continue n'est jamais exactement entière.

## 4. Qualité (300 lignes par classe, contre train_monitor)

| Mesure | Réel (témoin) | SMOTE | A | B | C |
|---|---:|---:|---:|---:|---:|
| KS moyenne ↓ | 0,046 | 0,054 | 0,101 | 0,115 | 0,124 |
| KS classes rares ↓ | 0,043 | 0,052 | 0,111 | 0,118 | 0,127 |
| Wasserstein normalisée ↓ | 0,049 | 0,062 | 0,058 | 0,082 | 0,075 |
| Écart de corrélation intra-classe ↓ | 0,060 | 0,062 | 0,064 | 0,093 | 0,072 |
| Lignes invalides après typage ↓ | 0 % | 6,8 % | 54,2 % | **21,0 %** | 53,5 % |
| Ordre violé de plus de 1 % ↓ | 0 % | 1,9 % | 48,4 % | **14,2 %** | 48,2 % |
| Totaux faux de plus de 5 % ↓ | 0,0 % | 1,0 % | 27,3 % | 21,6 % | 27,3 % |
| Copies exactes du train | sans objet | 1,1 % | 0 % | 0 % | 0 % |
| Couverture (diversité) ↑ | 0,98 | 0,96 | 0,52 | 0,39 | 0,40 |

Une projection comptable facultative ramène les invalides sous 0,2 %, en modifiant 6 à 8 % des cellules. Elle est rapportée à part : ce n'est pas une performance du générateur, et elle n'améliore pas le RF (0,804).

Comparaison historique indicative (protocole différent, 64 variables) : l'ancien modèle A avait une KS de 0,499 et 100 % de lignes invalides.

## 5. Utilité applicative (test réel, moyenne de 3 graines)

Même réel (20 000 flux au plus par classe) ; les 7 classes rares sont portées à 5 000 exemples par chaque méthode.

| Scénario | RF F1 macro | RF rappel rares | RF précision rares | MLP F1 macro | MLP rappel rares | MLP précision rares |
|---|---:|---:|---:|---:|---:|---:|
| Réel | 0,808 | 0,700 | 0,681 | 0,757 | 0,690 | 0,595 |
| + SMOTE | 0,795 | 0,703 | 0,656 | 0,760 | 0,696 | 0,569 |
| + A | 0,810 | 0,725 | 0,669 | 0,761 | 0,715 | 0,565 |
| + B | **0,813** | **0,729** | 0,676 | **0,764** | 0,714 | 0,572 |
| + C | 0,811 | 0,710 | 0,681 | 0,761 | 0,711 | 0,566 |

- RF, F1 macro : B dépasse SMOTE de 0,013 à 0,022 selon la graine ; face au réel seul, l'écart va de -0,000 à +0,008.
- MLP : les écarts de F1 changent de signe selon la graine ; aucune conclusion.
- Le rappel des classes rares progresse, mais leur précision baisse légèrement avec A et B.

## 6. Ablation MLP / CNN (modèle A, 1 500 itérations, lot de 128)

| | KS ↓ | Invalides ↓ | Couverture ↑ | Paramètres du générateur |
|---|---:|---:|---:|---:|
| MLP | 0,169 | 70 % | 0,06 | 174 013 |
| CNN 8×8 | 0,339 | 84 % | 0,02 | 25 329 |

Le MLP est meilleur à ce budget. Le CNN a toutefois dû être réduit pour tenir sur CPU : l'ablation confond architecture et capacité, et aucun des deux n'a convergé. Hypothèse plausible mais non testée : l'ordre des variables dans la matrice ne crée pas de voisinage spatial utile.

## 7. Analyse des échecs

1. **Bot** : rappel de 0,16 sur le test avec toutes les méthodes, contre 0,97 à 0,99 sur train_monitor (RF). Cela suggère un changement de distribution entre le début et la fin de la capture ; un générateur entraîné sur le début ne peut pas le combler.
2. **XSS / Brute Force** : B fait passer le rappel XSS (RF) de 0,25 à 0,53, mais celui de Brute Force baisse de 0,81 à 0,65. Fusionnées, elles sont déjà détectées à 98 % sans augmentation.
3. **Gain le plus net hors Web** : DoS Slowhttptest, rappel de 0,90 à 0,99 (RF, B).
4. **Compromis de B** : plus plausible, mais moins diversifié. Ses invalides remontent en fin d'entraînement (15 % à 25 % sur le suivi).
5. **C** n'améliore pas les distributions des classes rares par rapport à A.
6. **Relations exactes** : un réseau à sorties continues les approche sans les satisfaire. Piste : ne générer que les variables primaires et calculer les autres.

## 8. Limites

- Une seule graine d'entraînement par GAN : les 3 graines ne mesurent que la variabilité des classifieurs et des tirages.
- Trois graines ne suffisent pas pour un test statistique.
- L'échelle des pénalités de B (0,5) a été fixée d'après des essais à 1,0 et 0,2, sans recherche systématique.
- Fidélité mesurée sur au plus 300 flux réels par classe (46 pour XSS).
- L'analyse Web fusionnée a été décidée après lecture du test : elle est explicative, pas confirmatoire.

## 9. Correction apportée à la comparaison SMOTE

L'ancien `src/evaluation/smote.py` calcule en float32 standardisé, ce qui transforme des zéros en petites valeurs négatives (KS 0,235 au lieu de 0,054 ; 96 % d'invalides au lieu de 7 %). L'étude finale utilise le même algorithme en float64. L'ancien fichier et ses résultats sont conservés.

## 10. Reproduction et livrables

```
python -m src.final.data fit ; python -m src.final.data monitor
python -m src.final.train --variant A --iters 12000 --lr 4e-4 --every 1000 --tag A_final
python -m src.final.train --variant B --pw 0.5 --iters 12000 --lr 4e-4 --every 1000 --tag B_final
python -m src.final.train --variant C --iters 12000 --lr 4e-4 --every 1000 --tag C_final
python -m src.final.quality REEL SMOTE A_final B_final C_final abl_mlp abl_cnn
python -m src.final.downstream fit 1        # puis 2 et 3
python -m src.final.downstream score monitor
python -m src.final.downstream freeze ; python -m src.final.data test ; python -m src.final.downstream score test
python -m src.final.deliverables
```
Les scripts refusent d'écraser modèles, caches et scores existants.

- Modèles : `models/final/{A,B,C}_final.pt` ; classifieurs : `models/final/classifiers/`
- Exemples 8×8 et tables : `results/final/examples/` ; figures : `results/final/figures/`
- Tableaux : `results/final/comparatif_qualite*.csv`, `results/final/downstream/`
