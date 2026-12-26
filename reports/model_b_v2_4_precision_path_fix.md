# B v2.4 — Correction ciblée du chemin numérique

## Décision

**READY_FOR_RECALIBRATION**

La correction du chemin d'audit réel est en place et les tests de régression demandés passent sans changement du validateur ni de ses tolérances. Cela autorise une nouvelle calibration à être examinée comme étape ultérieure; B v2 n'est pas déclaré prêt pour l'entraînement.

## Correction appliquée

Fichier modifié : `src/training/calibrate_model_b_v2_weights.py`.

- `read_fit_sample_and_audit` conserve les lots réels en `np.float64` au lieu de les convertir en `np.float32`.
- La nouvelle fonction `inverse_train_fit_values` vérifie le type et la forme avant l'inversion. Elle lève `TypeError` si le chemin d'audit reçoit un tableau qui n'est pas en `float64`.
- La reconstruction native applique toujours le même calcul du scaler : `z * scale + mean`, avec les paramètres nommés dans le même ordre que les features.
- Le calcul du critic utilise une copie `float32` distincte, conformément au type des poids du MLP. Cette copie n'est pas utilisée pour la reconstruction des vraies données ni pour leur validation.
- Le test négatif rejoue l'ancien chemin volontairement : conversion en `float32`, puis promotion en `float64` et inversion. Il reproduit toujours les 960 lignes invalides. Cela vérifie que le résultat vient de la suppression du détour de précision et non d'une tolérance assouplie.

Parcours des types après correction :

| Étape | Type |
|---|---|
| Lecture CSV train-fit | Pandas/NumPy `float64` |
| Réservoir stratifié | NumPy `float64` |
| Lot destiné à l'audit | NumPy `float64` |
| Vérification avant l'inverse | exige `float64`; sinon erreur |
| Inversion du scaler et validateur | NumPy `float64` |
| Copie distincte destinée au critic | Tensor PyTorch `float32`, jamais réutilisé pour l'audit |

Avant correction, le lot de lecture/réservoir était en `float64`, puis `np.asarray(..., dtype=np.float32)` le quantifiait au moment de constituer les lots. Le code le promouvait ensuite en `float64` juste avant l'inversion, sans restaurer la précision perdue.

## Résultats de régression

| Contrôle | Résultat | Attendu | Statut |
|---|---:|---:|---|
| Échantillon calibration, lot 1 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 2 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 3 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 4 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 5 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 6 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 7 | 0/120 invalide | 0 | réussi |
| Échantillon calibration, lot 8 | 0/120 invalide | 0 | réussi |
| Total des mêmes lignes déterministes | **0/960 invalide** | 0 | réussi |
| Contrôle monitor (10 premiers par classe) | **0/120 invalide** | 0 | réussi |
| Ancien chemin volontairement reproduit | **960/960 invalides** | 960 | réussi |
| Garde de dtype appelée avec `float32` | `TypeError` levée | rejet | réussi |

L'échantillon 960 a été reconstruit avec le seed 44117 et le protocole stratifié de calibration. Les mêmes lignes alimentent le chemin corrigé et le contrôle négatif `float32`. Le monitor reprend son protocole précédent, sur `train_monitor.csv` uniquement.

### Fixtures

Les **19 fixtures existantes** de `src/models/test_plausibility_penalties_v2.py` passent. Cinq fixtures strictes supplémentaires couvrent :
- un exemple natif valide;
- une valeur réellement non entière, `Total Fwd Packets = 1.25`, rejetée;
- un port hors bornes, rejeté;
- une relation Idle inversée, rejetée;
- la sentinelle `Flow IAT Min = -1`, conservée comme non résolue et non invalidante.

Les cinq fixtures supplémentaires passent. Les tolérances, le schéma, les règles de compteurs et le traitement des sentinelles n'ont pas été changés.

Le résultat détaillé des 25 contrôles de chemin et fixtures se trouve dans [le tableau CSV](../results/tables/model_b_v2_4_precision_regression_tests.csv). La commande de reproduction des tests sur données train-only est dans [run_model_b_v2_4_precision_regression.py](../src/evaluation/run_model_b_v2_4_precision_regression.py).

## Sorties générées et contraintes conservées

Cette correction ne change ni le générateur ni les sorties générées. Pour les futurs audits de sorties en `float32`, l'inversion doit utiliser la meilleure précision disponible; une conversion après génération ne recrée pas les bits perdus. Une véritable non-intégralité doit rester distinguée d'une erreur de quantification mesurée. Aucune tolérance générale ne doit être ajoutée sans propagation d'erreur quantifiée et fixtures négatives.

Les quatre bornes candidates de compteurs restent des indicateurs d'audit empirique. `Flow IAT Min = -1` reste une sentinelle non résolue. Aucun poids, architecture, scaler ou règle n'a été modifié.

## Fichiers et empreintes

Modifiés ou créés pour cette étape :

| Fichier | Changement | SHA-256 |
|---|---|---|
| `src/training/calibrate_model_b_v2_weights.py` | Lots audit en float64, helper d'inversion avec garde dtype, copie float32 isolée pour le critic | `08508EF827DB59F7642F772B864214B6888E30D28B86C097FA90B20CD0201F32` |
| `src/evaluation/test_constraint_validator_v2_regression.py` | 5 fixtures positives/négatives strictes | `00402C047E97CA9E1CFA95FDE5F9D8313DBA1E1819A793CB793A8FC2A14BD761` |
| `src/evaluation/run_model_b_v2_4_precision_regression.py` | Procédure reproductible train-only et génération du tableau | `35628E9D0DBEDC09F254DF0D9EEE56CA6AB015F5BD6EB26638E24D00E7A4DBEC` |
| `results/tables/model_b_v2_4_precision_regression_tests.csv` | Résultats des contrôles | `739582E86C8D39118A291BD8C57EE1AD619C81D2265D2B9E856EFE932F7C6DB6` |

Les empreintes SHA-256 avant et après concordent pour le validateur, le schéma, les deux fichiers train B v2 et les paramètres du scaler. Par exemple : validateur `68E5B21F...D130F79B`; `train_fit.csv` `7689B52D...11B32EA6`. Aucun fichier checkpoint n'a été modifié.

## Limites et confirmation de périmètre

La vérification porte sur la précision du chemin d'audit des données réelles et sur le validateur existant; elle n'évalue pas la qualité d'échantillons générés et ne remplace pas une nouvelle calibration complète.

**Aucun entraînement, optimiseur, mise à jour de paramètres ou calibration complète n'a été lancé. Aucun dataset synthétique n'a été généré. `test.csv` n'a pas été ouvert ou lu. Les données sources, le validateur, le schéma, les paramètres du scaler et les checkpoints A0/B v1 sont restés inchangés.**

