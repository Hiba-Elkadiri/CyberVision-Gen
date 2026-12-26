# Tâche 2 — Baseline Random Forest et SMOTE

Lancer depuis la racine du projet :

```bash
python src/evaluation/run_baseline.py
```

Le script prend un échantillon aléatoire reproductible d'au plus 50 000 flux par classe dans le train. Il entraîne le même Random Forest sur les lignes réelles puis sur leurs versions rééquilibrées par SMOTE. Les deux modèles sont évalués par blocs sur l'intégralité du même test réel, qui n'est jamais utilisé pour l'entraînement ou SMOTE.

Les métriques globales, résultats par classe, matrices de confusion, modèles et protocole sont sauvegardés dans `results/`, `models/`. Le rappel des classes ayant moins de 5 000 lignes dans l'échantillon train est reporté séparément. Si `imbalanced-learn` n'est pas installé et que le réseau est indisponible, le script emploie son implémentation SMOTE locale standard fondée sur les voisins et l'interpolation, et l'indique dans le protocole.
