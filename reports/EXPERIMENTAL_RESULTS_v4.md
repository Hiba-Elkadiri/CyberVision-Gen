# Résultats expérimentaux — hybrid v4 A smoke

## Statut

Smoke technique limité, A seulement. Ce n'est pas une convergence, une comparaison scientifique multi-seed ou une évaluation finale. B et C n'ont pas été démarrés.

## Configuration et ressources

- CPU, PyTorch local, graine 94119 ; initialisation des poids depuis zéro.
- Données d'ajustement : `train_fit` uniquement ; 50 000 lignes max pour l'échelle E1 et jusqu'à 256 lignes/class dans le réservoir stratifié.
- 40 mises à jour du critic et 40 du générateur, lot 8, une mise à jour critic par mise à jour générateur.
- RAM disponible avant : 2,58 Gio ; après : 2,71 Gio.
- Temps mesuré dans le runner pour les mises à jour : 0,48 s environ (hors préparation et lancement Python).
- `train_monitor` non utilisé pour l'entraînement ; `test.csv` non lu.
- Génération : 60 lignes, cinq par chacune des 12 classes.

## Comportement d'apprentissage et sauvegarde

Toutes les losses et les gradients consignés sont finis. Norme L2 du gradient générateur : min 0,135, max 0,297. Entre le premier et le dernier pas, la loss du critic passe de 9,484 à 4,854, le gradient penalty de 0,942 à 0,831 et la loss adversariale générateur de -0,324 à 2,676. Cette évolution sur 40 pas ne démontre pas que les distributions sont apprises.

Checkpoint : `models/experiments/hybrid_v4_a_smoke/a_hybrid_v4_a_smoke.pt`. Les empreintes des checkpoints historiques et des checkpoints v3 protégés sont inchangées.

## Comparaison au smoke v3 A

Même validateur v2.2, mêmes classes et même taille générée (60). Le smoke v3 A avait seulement deux pas générateur.

| Famille de règles (60 échantillons) | v3 A | v4 A | Changement |
|---|---:|---:|---:|
| Lignes invalides, validateur strict | 60 (100 %) | 60 (100 %) | Aucun gain sur le critère ligne valide |
| Violations d'intégralité | 1 560 | 0 | Éliminées sur les variables déclarées entières |
| Violations non négatives | 1 358 | 391 | Réduction, les règles liées aux valeurs négatives observées restant en échec |
| Violations d'ordre min/moy/max | 329 | 268 | Réduction partielle, relations encore violées |
| Violations de bornes | 6 | 0 | Aucune sur les règles `bounds` de ce lot |
| Valeurs non finies | 0 | 0 | Stable |
| Contrôles empiriques d'égalité | 240 | 177 | Amélioration partielle, pas une contrainte dure |

Les comptes de règles sont extraits des lignes globales (`group=__all__`) du validateur, sans double comptage des groupes par classe. Les violations d'intégralité v3 sont cumulées par variable et observation ; v4 émet des valeurs entières en passe avant.

Le validateur strict maintient 100 % de lignes invalides. La réduction par famille est réelle mais ne satisfait donc pas le critère nécessaire pour poursuivre les variantes B/C. De plus, le validateur continue à rejeter `Flow IAT Min` et d'autres variables où la définition de la contrainte contredit les observations négatives train-only ; aucune signification de sentinelle n'est attribuée ici.

## Artefacts

- Génération : `data/synthetic/hybrid_v4_a_smoke_20261219/a_native.csv` et `metadata.json`.
- Historique/paramètres/empreintes : `results/tables/hybrid_v4_a_smoke_history.json`.
- Comparaison par feature : `results/tables/hybrid_v3_vs_v4_a_feature_comparison.csv`.
- Comparaison des triplets : `results/tables/hybrid_v3_vs_v4_a_triplet_comparison.csv`.
- Violations non nulles par classe et règle pour A v3/v4 : `results/tables/hybrid_v3_v4_a_violations_by_class.csv`.
- Générateur, runner et tests : `src/models/conditional_wgan_gp_hybrid_v4.py`, `src/training/train_hybrid_v4_a_smoke.py`, `src/generation/generate_hybrid_v4_a_smoke.py`, `tests/models/test_hybrid_v4_projection.py`.

## Décision et suites proposées

**A v4 n'a pas atteint le seuil de validité requis : ne pas commencer B/C.** La prochaine étape utile est une investigation/ablation isolée E5 sur les triplets et une clarification formelle des règles non négatives applicables aux features à valeurs négatives train-only. Après accord sur ces définitions, relancer un A-only smoke, avec critères de réussite pré-enregistrés : baisse du taux strict de lignes invalides, baisse des violations par famille sans dégradation marquée des distributions, et maintien des égalités observées.
