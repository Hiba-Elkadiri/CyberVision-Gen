# Modèle B — proposition d'architecture

## Base conservée depuis A0

A0 utilise un générateur conditionnel MLP : embedding de classe de dimension 32 concaténé au bruit latent de dimension 64, puis couches linéaires 256 → 256 → 128 → 64, LayerNorm/ReLU dans le générateur. Le critic concatène son embedding de classe à la ligne et utilise 256 → 256 → 128 → 1 avec LeakyReLU. Le gradient penalty est calculé sur interpolations entre lignes réelles et générées.

Pour l'expérience B initiale, conserver cette architecture, le bruit, l'embedding, le critic, la loss Wasserstein et `lambda_gp=10`. La seule différence méthodologique est l'ajout des termes de plausibilité à la loss du générateur. Ne pas charger/sauvegarder sous le chemin A0 : le nouveau checkpoint doit être `models/model_b_conditional_wgan_gp.pt`.

## Intégration proposée

1. Construire `PlausibilityPenalty` à partir du schéma versionné et des statistiques train-only (`μ`, `σ`, IQR/fallbacks); les enregistrer dans le checkpoint B.
2. Garder les tenseurs standardisés comme entrée du critic et pour la loss Wasserstein. Dans le générateur uniquement, convertir chaque faux échantillon une fois en float64 unités d'origine pour calculer les contraintes.
3. Calculer et journaliser `L_neg`, `L_int`, `L_bound`, `L_ord`, `L_eq` séparément. La perte totale du générateur est la formule du document mathématique.
4. Ne pas changer la mise à jour critic : `fake_score - real_score + lambda_gp * GP`. Le critic ne reçoit pas de gradients des pénalités.
5. Les interrupteurs et poids sont indépendants; un poids désactivé vaut effectivement zéro. Un mode audit de batch peut aussi calculer les violations du validateur en unités originales sans rétropropagation.
6. Conserver une seule génération A/B sans réparation automatique. Publier les mesures brutes avant toute expérience ultérieure de projection.

## Journal d'entraînement requis

Par époque : pertes G Wasserstein et pénalisée, chaque pénalité avant pondération, chaque contribution `λL`, critic loss, gradient penalty, violations dures par famille (taux et occurrences), taux Flow-IAT-Min sentinelle, temps et graine. Les paramètres du scaler, le hash/version du schéma, classes, lignes d'entraînement, configs et versions logicielles accompagnent le checkpoint B.

Un checkpoint candidat n'est sauvegardé que dans le nouveau chemin B. Enregistrer la configuration effective et l'historique dans des fichiers `model_b_*`; ne pas écraser les sorties A0.

## Garde-fous d'implémentation

- Toutes les constantes de pénalité sont dérivées du train uniquement; aucune statistique du test ne sert au calcul.
- Le masque du sentinelle Flow IAT Min est rapporté; la valeur `-1` demeure intacte.
- Les vérifications discrètes et les égalités sont évaluées dans les unités d'origine, avec tolérance numérique documentée.
- Les critères d'évaluation A0/B sont les mêmes scripts, paramètres, compteurs par classe, tailles d'échantillon et graines de génération autant que possible.
- `evaluate_model_a.py` conserve des métriques de marginales, corrélations et doublons, mais son ancien `constraint_report` n'est pas le validateur corrigé. Un runner A/B devra utiliser `constraint_validator.validate_frame` pour A0 comme B et recalculer A0 avec ce validateur avant comparaison.
- La configuration indique `dry_run_only: true` tant que les choix en attente ne sont pas validés. Ce document ne déclenche aucun entraînement.
