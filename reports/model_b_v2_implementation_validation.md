# Modèle B v2 — implémentation et validation technique

**Statut :** implémentation et contrôles techniques terminés; entraînement non lancé.  
**Date :** 11 décembre 2026.

## Périmètre respecté

Le modèle B v2 est séparé des implémentations précédentes. Les entrées proviennent uniquement de `data/processed/train.csv`. Aucun fichier de test n’a été lu; aucun entraînement, pas d’optimiseur, aucune sauvegarde de checkpoint et aucune génération de jeu synthétique n’ont eu lieu. La sortie aléatoire du générateur dans le smoke test est une passe en mémoire, utilisée uniquement pour valider les dimensions, les losses et les gradients.

Les fichiers source et le checkpoint A0/B v1 n’ont pas été modifiés. Le smoke test a vérifié les SHA-256 avant et après :

- A0 : `4a10e992f7003bb829426bfd64f3ef6a09add3cbc98fcd45f626428e67851dd0`
- B v1 : `a7254c175c1f9bd8c5816236eafe9e9587dd82bcb8a5994fcbbdf63b2cad15a1`

## Implémentation livrée

- Schéma proposé v2.0.1 : 61 variables dans l’ordre canonique, 33 entières et 28 continues. L’alias de longueur d’en-tête dupliquée est exclu. Les relations d’égalité des sous-flux restent des moniteurs empiriques.
- Préparation distincte `train_fit` / `train_monitor`, stratifiée par classe; l’ancien scaler train est inversé une seule fois, puis le nouveau `StandardScaler` est ajusté sur `train_fit` uniquement. Les échelles robustes sont également dérivées du train-fit.
- Générateur et critique MLP conditionnels v2, dimension d’entrée/sortie contrôlée à 61, gradient penalty WGAN-GP.
- Pénalités différentiables configurables pour non-négativité, intégralité périodique normalisée, bornes, relations min/moyenne/max et bornes supérieures des compteurs d’événements. La sentinelle `Flow IAT Min = -1` reste non résolue et masque uniquement les termes incompatibles de sa variable/sa relation. Les sentinelles de fenêtres initiales sont conservées.
- Mesures de losses et diagnostics de gradients par famille, incluant normes, ratios/cosinus face à l’adversarial et contrôles de valeurs non finies.

## Vérifications exécutées

- **19 fixtures artificiels : réussis**, couvrant INT-01..05, UNIT-01/02, PORT-01, SENT-01..03, ORD-01, COUNT-01, ALIAS-01, SUB-01, DOWNUP-01, dimensions et gradient.
- **Découpage train-only :** 1 589 039 lignes train-fit et 176 560 train-monitor (12 classes; total 1 765 599). Les contrôles d’effectifs par classe du script ont réussi.
- **Valeurs sentinelles :** 2 308 occurrences de `Flow IAT Min = -1` dans le train, comptées et conservées; aucune réparation/suppression.
- **Smoke sans optimiseur :** batch train-fit 24 × 61 (2 exemples par classe); sortie générateur 24 × 61; score critique 24; losses Wasserstein/gradient penalty et pertes de plausibilité finies; gradient du générateur fini et non nul (norme L2 5.54).
- **Monitor réel :** contrôle de 120 lignes (10 par classe), après reconversion en unités natives; 0 ligne invalide selon le validateur v2.
- **Checkpoints :** les deux SHA-256 ci-dessus sont identiques avant et après.

## Point de vigilance avant l’entraînement

Les poids candidats valent 1.0. Sur l’unique lot de smoke, les normes L2 des gradients de pénalité du générateur, rapportées à l’adversarial, sont environ : non-négativité 0.81, intégralité 5.61, bornes 1.10, ordre min/moyenne/max 1.55 et bornes des compteurs 18.61. Ces valeurs ne sont pas des résultats d’entraînement; elles montrent que la famille des compteurs (et, dans une moindre mesure, l’intégralité) peut dominer. Il faut faire une courte étude de sensibilité/calibration des poids sur lots train-fit et confirmer les seuils d’alerte avant d’autoriser l’entraînement complet.

Les 24 sorties du générateur initialisé aléatoirement sont invalides selon les contraintes dures. C’est un diagnostic de l’initialisation non entraînée, pas une mesure de qualité de B v2.

## Fichiers créés

- Schéma et configuration : `configs/plausibility_constraints_v2_1_proposed.json`, `configs/model_b_v2_1_experiment_proposed.yaml`
- Code : `src/models/conditional_wgan_gp_v2.py`, `src/models/plausibility_penalties_v2.py`, `src/evaluation/constraint_validator_v2.py`, `src/data/prepare_model_b_v2_data.py`, `src/training/model_b_v2_components.py`, `src/training/smoke_test_model_b_v2.py`
- Fixtures : `src/models/test_plausibility_penalties_v2.py`
- Données dérivées train-only : `data/processed/model_b_v2/train_fit.csv`, `data/processed/model_b_v2/train_monitor.csv`; paramètres : `data/splits/model_b_v2_preprocessing_parameters.json`
- Résultats techniques : `results/tables/model_b_v2_fixture_tests.txt`, `results/tables/model_b_v2_smoke_test.json`

**Décision :** validation technique de l’implémentation réussie, mais je recommande de ne pas démarrer l’entraînement avant la calibration des poids, surtout pour la pénalité des compteurs. Aucun modèle B v2 entraîné n’existe à ce stade.
