# Instructions d'exécution

Commandes à lancer depuis la racine du projet. Résultats obtenus sous Python 3.13, PyTorch CPU, 4 cœurs et 16 Go de RAM.

## 1. Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Données (absentes du dépôt)

Placer les 8 CSV de CIC-IDS2017 (version *MachineLearningCSV*) dans `data/raw/`, puis :

```powershell
python src/data/prepare_dataset.py          # nettoyage, dédoublonnage, partition 70/30
python src/data/prepare_model_b_v2_data.py  # train_fit / train_monitor, 61 variables
python -m src.final.data fit                # caches binaires
python -m src.final.data monitor
```

Prévoir environ 7 Go de disque. `prepare_model_b_v2_data.py` refuse d'écraser `data/splits/model_b_v2_preprocessing_parameters.json`, fourni dans le dépôt : pour régénérer les partitions, déplacer d'abord ce fichier, puis vérifier que le nouveau est identique (hors chemins).

## 3. Tests

```powershell
python -m pytest tests src/models src/evaluation -q
```

79 tests passent avec les données en place ; une partie échoue sans elles.

## 4. Utiliser les modèles fournis (sans les données)

```python
from src.final.synth import gan_rows
from src.final.models import typed
from src.final.data import CLASSES, FEATURES

# 10 flux synthétiques par classe avec le modèle B, en unités natives
x, y = gan_rows("B_final", {c: 10 for c in range(len(CLASSES))}, seed=1)
x = typed(x)  # arrondi des variables entières
```

## 5. Reproduire l'étude

Les scripts refusent d'écraser les sorties existantes : travailler dans une copie du projet sans `models/final/` ni `results/final/`.

```powershell
# Entraînement : 32 à 37 min par modèle, les trois en parallèle
python -m src.final.train --variant A --iters 12000 --lr 4e-4 --every 1000 --tag A_final
python -m src.final.train --variant B --pw 0.5 --iters 12000 --lr 4e-4 --every 1000 --tag B_final
python -m src.final.train --variant C --iters 12000 --lr 4e-4 --every 1000 --tag C_final

# Ablation MLP / CNN
python -m src.final.train --variant A --batch 128 --iters 1500 --every 250 --tag abl_mlp
python -m src.final.train --variant A --arch cnn --batch 128 --iters 1500 --every 250 --tag abl_cnn

# Qualité des données synthétiques
python -m src.final.quality REEL SMOTE A_final B_final C_final abl_mlp abl_cnn

# Classifieurs (3 graines), puis validation interne
python -m src.final.downstream fit 1
python -m src.final.downstream fit 2
python -m src.final.downstream fit 3
python -m src.final.downstream score monitor

# Gel, puis évaluation unique sur le test
python -m src.final.downstream freeze
python -m src.final.data test
python -m src.final.downstream score test

# Figures, tableaux et exemples 8x8
python -m src.final.deliverables
```

Le test ne doit pas servir à choisir ou à régler un modèle : utiliser `train_monitor`.

## 6. Où trouver les résultats

| Fichier | Contenu |
|---|---|
| `results/final/comparatif_qualite.csv` | qualité A / B / C / SMOTE / ablation |
| `results/final/downstream/tableau_test.csv` | scores des classifieurs sur le test |
| `results/final/downstream/per_class_test.csv` | résultats par classe |
| `results/final/examples/` | matrices 8×8 et tables d'exemples |
| `results/final/figures/` | convergence, matrices, scores, confusions |
| `results/final/FREEZE.json` | empreintes des artefacts gelés avant le test |
