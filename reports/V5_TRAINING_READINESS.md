# A v5 — readiness

**NO-GO pour smoke d'entraînement pour l'instant.** La paramétrisation vise les quatre états et les cinq triplets mixtes sans arrondir indépendamment les trois coordonnées. Toutefois, les tests nouvellement écrits n'ont pas pu être relancés après correction de syntaxe, car la RAM disponible mesurée est restée sous 1 Gio. L'intégration bout en bout n'est donc pas démontrée.

Prochaine étape : attendre que la RAM disponible soit supérieure au seuil configuré, exécuter `python -m pytest tests/models/test_hybrid_v5_technical.py tests/representations/test_hybrid_prototypes_61d.py tests/models/test_hybrid_v4_projection.py -q`, corriger les assertions ou défauts éventuels, puis exécuter la suite ciblée complète. Ne préparer le smoke qu'après succès. Le GP continu-only exclut les coordonnées discrètes de la norme mais conserve l'interpolation des entrées critic; GP mixte est plus comparable à v4 mais pénalise des segments hors support. Les deux restent candidats, aucune sélection n'est faite.

Configuration de référence non entraînable : `configs/model_hybrid_v5.yaml` (`training_enabled: false`). Le point d'entrée `src/training/train_hybrid_v5.py` est verrouillé. Aucun entraînement, génération, accès à test ou usage de train_monitor n'a été effectué.
