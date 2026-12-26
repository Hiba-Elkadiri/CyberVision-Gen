# Rapport final technique — CyberVision Gen / Fiche 11

**État au 19 décembre 2026 : projet fonctionnel au niveau pipeline expérimental; critères scientifiques finaux non satisfaits.** Aucun score n’est inventé. Le test historique ayant été utilisé lors d’expériences antérieures, il n’est pas présenté comme vierge. `test.csv` n’a pas été lu au cours de cette mission.

## Synthèse

Le projet possède un pipeline CIC-IDS2017 préparé, un espace canonique de 61 features, des modèles conditionnels WGAN-GP MLP A/B/C versionnés pour expérimentation, des transformations hybrides E1/E2, un mapping 8×8 masqué, un générateur d’exemples, un validateur central et des tests. Un smoke depuis zéro a démontré l’exécution technique CPU et la sauvegarde d’artefacts. Il a aussi révélé un échec net : **60/60 sorties de chaque variante sont invalides** après deux updates générateur. Aucun entraînement convergé ni bénéfice de classification n’est démontré.

## Couverture Fiche 11

| Critère | État | Preuve / limite |
|---|---|---|
| CIC-IDS2017, ≤64 features numériques | Réalisé dans le pipeline préparé | Profil canonique de 61 features; IP non incluses dans le vecteur. |
| Valeurs manquantes/Inf et normalisation train-only | Réalisé/documenté | Rapport de préparation et scaler train_fit. |
| Dédoublonnage avant partition | Réalisé selon le code historique | Hash de ligne 64 bits; risque théorique de collision documenté dans l’audit de provenance. |
| Partition temporelle au sein des fenêtres | Partiellement établi | Split par fichiers source/fenêtres × labels, 70/30 selon l’ordre des lignes; ordre chronologique des flux et séparation des sessions non vérifiables sans timestamp/provenance. |
| Classes très rares | Réalisé/documenté | Exclues sous 50 lignes après dédoublonnage : Heartbleed, Infiltration, Web Attack Sql Injection. |
| Conditional WGAN-GP MLP depuis zéro | Réalisé au stade smoke | A/B/C v3, deux updates générateur par modèle, checkpoints expérimentaux. Pas convergés. |
| Modèle B avec plausibilité | Prototypé et smoke testé | Pénalités B v2.2 et poids candidats calibrés; aucune amélioration de validité sur 2 steps. |
| Conditionnement classes rares C | Smoke réalisé | Probabilité de classe inverse-racine de la fréquence train_fit; qualité non évaluée. |
| E1/E2 | Implémentés et intégrés à v3 expérimental | Asinh signé et 4 logits Bernoulli; tests round-trip/modalités/gradients. |
| E5 triplets conjoints | Prototype seulement | Codec et gradients testés pour 7 groupes; pas intégré aux générateurs. Les pénalités d’ordre B restent présentes. Flow IAT exclu d’E5. |
| Représentation 8×8 + masque | Réalisé et vérifié | 61 positions canoniques + 3 padding; exemples réels et générés visualisés. MLP demeure l’architecture du modèle. |
| Plausibilité des sorties | Échec expérimental | 100 % invalides pour A/B/C au smoke; intégralité et non-négativité dominent. |
| Distributions, corrélations, diversité, doublons | Partiel | Contrôles descriptifs, extrêmes train-fit, doublons exacts et règles sur petits échantillons; pas d’analyse de corrélations/KS robuste. |
| SMOTE et utilité downstream | Non réalisé pour les nouveaux modèles | Les anciens artefacts 64D ne sont pas comparables au protocole 61D. Les sorties du smoke ne sont pas assez fiables pour classifieurs. |
| Test indépendant vierge | Impossible à revendiquer | Test historiquement utilisé; aucun accès au fichier pendant cette mission. `train_monitor` est un holdout interne déjà employé par d’anciens pilotes. |
| Ablation MLP vs CNN | Non réalisée | La mise en matrice sert ici à l’affichage; aucune hypothèse spatiale physique n’est faite. |

## Protocole et intégrité

Le nouveau smoke a lu `train_fit.csv` en chunks pour constituer un réservoir aléatoire de 50 000 lignes pour E1 et un réservoir de jusqu’à 256 lignes par classe pour les updates. Les échelles ont été réajustées sur ce réservoir train_fit, jamais sur train_monitor et sans réutiliser les paramètres du premier smoke 256 lignes. Les modèles A/B/C ont été initialisés depuis zéro avec seeds enregistrées. Aucune donnée source n’a été réécrite, aucun ancien checkpoint n’a été utilisé ni écrasé, aucun résultat historique n’a été remplacé.

`train_monitor` a uniquement servi à prendre un exemple descriptif par classe pour l’illustration; ses tables d’audit préexistantes servent aux comparaisons descriptives. Le test n’a pas été ouvert. Le split d’origine et l’exclusion des rares sont documentés dans `data/splits/preparation_report.json`.

## Ressources et limites

Python 3.13.2; PyTorch 2.10.0+cpu; CUDA non disponible; 4 cœurs physiques/8 logiques; RAM 15,69 Gio au total et environ 2,89 Gio disponibles lors de la dernière mesure; 34,48 Gio libres sur C:. La faible marge reste un risque pour les scans répétés et l’entraînement complet. Aucun accès à un GPU externe n’est connecté. Les anciens benchmarks CPU donnent une estimation très basse pour l’ancienne architecture, mais ne sont pas extrapolables à E1/E2 v3; les six pas du nouveau smoke ne donnent pas un débit fiable.

## Fichiers de cette étape

Code : `src/representations/hybrid_prototypes_61d.py`, `src/representations/matrix_8x8_61d.py`, `src/models/conditional_wgan_gp_hybrid_v3.py`, `src/training/train_hybrid_v3.py`, `src/generation/generate_hybrid_v3.py`, `src/evaluation/validate_hybrid_v3_samples.py`, `src/visualization/visualize_hybrid_v3_examples.py`.

Configuration/mapping : `configs/model_hybrid_v3_smoke.yaml`, `configs/feature_map_8x8_61d.json`.

Tests : `tests/representations/`, `tests/models/test_conditional_hybrid_v3.py`; 63 tests + 9 sous-tests passés.

Résultats : `reports/EXPERIMENTAL_RESULTS.md`, `results/tables/hybrid_v3_smoke_*`, `data/synthetic/hybrid_v3_smoke_20261219/`, `results/examples/hybrid_v3_smoke_20261219/`, `results/figures/hybrid_v3_smoke_8x8_examples.png`.

## Prochaines actions prioritaires

1. Diagnostiquer les représentations/sorties invalides sur un entraînement A plus long et contrôlé, après hausse de RAM ou GPU; définir une validation interne fixe et rappeler qu’elle n’est pas un test vierge.
2. Étudier les sorties dures des flags, le GP en espace mixte, l’intégralité et la non-négativité applicable; ne pas atténuer une règle uniquement pour faire baisser le taux d’invalidité.
3. Une fois A stable, exécuter B avec poids et règles enregistrés, puis C; générer des tables de qualité comparables et contrôler diversité, distributions, corrélations et doublons.
4. Seulement après des sorties suffisamment plausibles, comparer RF/MLP sur Real-only, Real+SMOTE et Real+Synthetic avec mêmes partitions; évaluer sur l’holdout interne et déclarer son statut historique.
5. Réserver une évaluation réellement indépendante à une source de données jamais utilisée, si disponible et autorisée. Ne pas recycler `test.csv` comme test vierge.

**Conclusion :** l’exécution technique de bout en bout est démontrée à petite échelle; la génération plausible, l’utilité downstream et les résultats finaux de la Fiche 11 restent à obtenir. Le présent rapport distingue explicitement cette réussite de pipeline de l’échec qualitatif observé.
