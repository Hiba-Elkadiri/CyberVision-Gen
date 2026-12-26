# Tâche 1 — Exploration et préparation de CIC-IDS2017

Les fichiers CIC-IDS2017 sont placés dans `data/raw/`. Pour reconstruire les rapports et le jeu préparé :

```bash
python src/data/inspect_dataset.py
python src/data/prepare_dataset.py
```

Le pipeline supprime globalement les doublons exacts avant partition, exclut les labels absents et les classes de moins de 50 exemples après dédoublonnage, traite ±inf comme manquants, impute par la moyenne calculée sur le train, sélectionne jusqu'à 64 variables par information mutuelle sur un échantillon du train, puis ajuste StandardScaler sur le train uniquement.

Les sorties sont `data/processed/train.csv`, `data/processed/test.csv`, les paramètres de prétraitement et le rapport dans `data/splits/`, les tableaux dans `results/tables/` et les graphiques dans `results/figures/`.

**Limite importante de la partition :** les CSV fournis ne comportent aucune colonne de date/heure. Le découpage réalisé conserve l'ordre des lignes et prend les premiers 70 % et derniers 30 % de chaque groupe fichier × label. C'est une approximation séquentielle, pas une chronologie vérifiée ; l'absence de fuite entre flux d'une même session ne peut donc pas être garantie avec cette version des CSV. Le rapport conserve explicitement cette limite.
