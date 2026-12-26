# Stratégie de correction proposée — hybrid v4

## Objectif et périmètre

v4 est une variante expérimentale isolée de A. Les artefacts v3, les checkpoints historiques et les données sources ne sont pas modifiés. La préparation et l'apprentissage utilisent exclusivement un réservoir par classe et un échantillon de 50 000 lignes tirés de `train_fit`. Ni `train_monitor` ni `test.csv` ne sont utilisés par le runner.

## Corrections incluses

### Quantification entière dans la passe avant

Pour les 33 variables inscrites comme entières dans les métadonnées, la valeur native est arrondie avec un estimateur straight-through :

`q(x) = x + stop_gradient(round(x) - x)`.

Le critic voit ainsi la représentation transformée de valeurs entières pendant l'apprentissage. Le gradient direct du générateur reste celui de l'identité. Cette méthode garantit l'intégralité en passe avant, mais ne garantit ni le support empirique observé, ni la cohérence entre variables. Elle est une approximation de gradient, pas une relaxation exacte du problème discret.

### Projection de signe limitée par l'audit train_fit

Une projection Softplus native est appliquée seulement aux variables sans valeur négative recensée dans l'audit `train_fit`. Les variables ayant des négatifs observés restent signées. Cela évite de transformer une contradiction connue entre le validateur et les données en correction silencieuse.

Limite : l'absence de négatif dans l'échantillon train observé ne prouve pas une loi physique universelle. Les variables sont non négatives dans ce smoke par choix de représentation dépendant du support, et cette décision doit rester révisable.

## Options comparées, mais non intégrées

| Option | Intérêt | Risque / raison de report |
|---|---|---|
| Clamp après génération | Respect immédiat de certaines bornes. | Réparation post-génération et distorsion statistique ; écarté. |
| Quantification entière STE | Sorties entières tout en gardant un gradient utilisable. | Gradient biaisé et valeurs hors support possibles ; testée en v4. |
| Têtes catégorielles/ordinales | Modélise les modalités exactes à faible cardinalité. | Cardinalités et fréquences par classe à traiter feature par feature ; non incluse dans ce premier test. |
| E5 triplets conjoints | Peut encoder l'ordre et des égalités exactes. | Nécessite une paramétrisation ajustée aux fréquences d'égalité et aux cas atypiques. Pas d'implémentation avant validation des écarts réels par classe. |
| GP sur variables continues seulement | Évite certaines interpolations hors support discret. | Modifie le coût Wasserstein et l'échelle du gradient ; à comparer par ablation. Le GP v4 reste le GP mixte existant. |
| Softplus toutes les variables | Résout les négatifs produits. | Contredit les négatifs train observés et l'origine inconnue ; écarté. |

## Tests effectués

Deux tests d'intégration/unitaires vérifient l'arrondi STE (sortie exacte et gradient identité), la sortie entière/non négative sélective et la finitude du calcul. La suite ciblée existante a ensuite passé : `65 passed, 9 subtests passed`.

Les ordres min/moyenne/max ne sont pas imposés dans v4. Les égalités fréquentes ne sont donc pas artificiellement supprimées ou fabriquées. Toute E5 devra préserver les fréquences d'égalité mesurées.

## Protocole et garde-fous

- Configuration dédiée : `configs/model_hybrid_v4_a_smoke.yaml`.
- Initialisation depuis zéro ; 40 mises à jour générateur et 40 mises à jour critic.
- Aucun chargement de checkpoint v3 pour initier le modèle.
- Refus d'écraser les dossiers non vides ou l'historique existant.
- Empreintes SHA-256 des checkpoints historiques et v3 vérifiées avant/après.
- Génération A seule, 5 sorties par classe, sans post-traitement réparateur.
- Évaluation par le validateur v2.2 existant ; celui-ci est conservé inchangé.

Une seule graine et cinq observations par classe donnent un test de fonctionnement très limité. Ce n'est ni une étude de convergence ni une validation de qualité applicative.
