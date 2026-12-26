# Préparation du modèle B — Conditional WGAN-GP avec plausibilité

## État

Conception et configuration préparées; **aucun entraînement n'a été lancé**. Le checkpoint A0, les CSV originaux/préparés et les échantillons A0 n'ont pas été modifiés. Le jeu de test n'a pas été lu.

## Référence factuelle

- Validateur actuel : `src/evaluation/constraint_validator.py`; audit A0 : `results/tables/a0_violations_by_rule_class.csv`, `a0_violations_by_feature_class.csv` et rapports d'investigation.
- A0 : 1 200/1 200 sorties invalides. Violations dominantes : valeurs non entières ou négatives, cohérence structurelle, ordres min/moyenne/max.
- Train : 2 308 valeurs reconstruites `Flow IAT Min=-1`; la sentinelle reste non résolue et n'est pas corrigée.
- A0 est un Conditional WGAN-GP MLP avec embedding de classe; critic et gradient penalty sont déjà séparés de la loss du générateur.

## Choix de conception proposés

Le schéma `configs/plausibility_constraints_v1.json` sépare 30 variables continues, 34 variables à valeurs entières, le port borné, deux sentinelles Init_Win autorisées, la sentinelle Flow IAT Min non résolue, huit triplets ordonnés, cinq égalités déterministes vérifiées sur le train, et deux relations empiriques surveillées seulement. Aucun champ sélectionné n'est considéré binaire : PSH/URG/SYN sont des comptes.

Les formules proposées sont dans `docs/model_b_penalties.md`. Les résidus sont calculés sur unités d'origine en inversant le scaler train une seule fois; les échelles robustes train-only et les moyennes par famille empêchent une variable d'amplitude élevée ou une longue liste de contraintes de dominer automatiquement. Flow IAT Min=-1 est exclu des termes concernés et suivi séparément. Les violations d'`count ≤ packets` restent en v1 des vérifications dures/moniteurs, en attente d'une décision avant de les ajouter à la loss.

La proposition d'intégration conserve l'architecture A0, la loss Wasserstein et le gradient penalty du critic. Les pénalités n'affectent que la mise à jour du générateur et leurs composantes sont suivies individuellement. Le checkpoint B est séparé. Aucun échantillon ne sera arrondi, filtré, projeté ou réparé automatiquement dans l'expérience de base.

## Protocole A0/B préparé

`configs/model_b_experiment.yaml` reprend les hyperparamètres A0 (cap 5 000/classe, batch 128, 40 époques, 50 étapes/époque, 5 mises à jour critic, latent 64, `lambda_gp=10`, Adam 1e-4, graine 42) et la graine de génération 1234, avec les mêmes 12 classes et le même validateur. Les candidats de poids `1.0` sont des valeurs provisoires après normalisation, pas des résultats; la sensibilité reste à valider. La configuration est marquée `dry_run_only: true`.

L'évaluation future utilisera les mêmes distributions marginales, écarts de corrélation, violations de contraintes et taux de doublons que pour A0. Le test réel reste réservé à l'évaluation ultérieure autorisée; il n'a pas été accédé lors de cette préparation.

**Point d'implémentation important :** l'ancien `constraint_report` intégré à `evaluate_model_a.py` comporte les erreurs corrigées lors de la phase 1. Pour une comparaison valide, le runner futur devra appliquer `constraint_validator.py` aux exemples A0 et B; les métriques marginales, corrélations et doublons de l'évaluateur restent la référence.

## Fichiers produits

1. `configs/plausibility_constraints_v1.json` — schéma de contraintes versionné.
2. `docs/model_b_penalties.md` — équations, normalisation et limites.
3. `docs/model_b_architecture.md` — intégration loss, critic, journaux et garde-fous.
4. `configs/model_b_experiment.yaml` — protocole et interrupteurs des familles de pénalités.
5. `reports/model_b_design.md` — synthèse, limites et décisions ouvertes.

## À valider avant tout entraînement

1. Le statut entier de `Down/Up Ratio`, qui est hérité du validateur et mérite une confirmation sur la définition de données utilisée.
2. Le masque exact de `Flow IAT Min=-1` : proposition actuelle, le préserver et masquer les seules pénalités non négatives/ordre qui le touchent, avec taux séparé.
3. Les poids initiaux et la grille de sensibilité; `1.0` est une proposition technique, pas une calibration empirique.
4. L'ajout éventuel de `count ≤ packets` à la loss du générateur; il reste actuellement un contrôle d'audit.
5. Le calendrier de l'évaluation d'utilité classificatoire et l'autorisation d'accéder au test à cette étape future.
6. Recalculer les taux de plausibilité A0 avec le validateur corrigé dans le futur runner commun A/B.

Après validation de ces points, l'implémentation peut être câblée et relue en mode sans entraînement; le lancement effectif de B restera une étape distincte.
