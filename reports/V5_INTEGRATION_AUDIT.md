# Audit d'intégration A v5

## Périmètre

Audit technique CPU sur tenseurs synthétiques uniquement. Aucun entraînement, aucune génération de dataset, aucun accès à `test.csv` ou `train_monitor`. v3/v4, leurs checkpoints, les prototypes historiques et le validateur sont inchangés. RAM disponible au début : 2,46 Gio; tests limités avec un thread.

## Défaut corrigé

La quantification STE était présente dans les décodeurs triplets, mais absente des features entières de la tête libre. Cela aurait laissé des compteurs/ports non entiers en sortie native. Le chemin libre quantifie maintenant en unités natives avec STE. Une assertion de test vérifie les 33 features entières sur batchs 1, 4 et 12. Les flags E2 restent décodés par seuil binaire. Les propriétés empiriques et sentinelles ne sont pas transformées en projection.

Un premier essai du test 12 classes a échoué à cause d'une ancienne assertion de batch=4 et d'un vecteur labels de longueur 12 dans le test de reproductibilité; les formes du test ont été alignées. Le test relancé passe.

## Couverture confirmée par les tests

- Batchs 1/4/12 et 12 indices de classe.
- Générateur natif 61D, 33 features entières, quatre flags binaires.
- Sept triplets dans les quatre états E5, avec égalités exactes et ordre natif.
- E1 avec échelles distinctes par feature, conversion table→8×8 et trois cases de padding masquées.
- Critic conditionnel, pertes et gradients finis, reproductibilité sous seed fixe.
- Validateur v2.2 détecte une violation d'intégralité injectée dans une fixture sans le modifier.
- GP classique et variante continue calculés sur petit lot dans le passage avant/arrière.

Commande exécutée : `python -m pytest -p no:cacheprovider tests/models/test_hybrid_v5_technical.py -q` — **3 passed in 6.42s**. Aucune autre suite n'a été lancée.

## Limites

Ces tests synthétiques ne démontrent ni adéquation statistique, ni stabilité d'entraînement, ni validité des données générées. Les sentinelles restent non résolues; les contraintes de non-négativité litigieuses, distributions et les limites du gradient penalty en espace mixte restent hors de cet audit. Le GP continu-only actuel exclut les dimensions discrètes de la norme mais interpole encore leurs valeurs d'entrée; ce choix reste méthodologiquement discutable.

## Décision

**PARTIAL GO pour un smoke A v5 court et contrôlé**, car la chaîne technique et les invariants structurels passent sur fixtures. Cela n'autorise pas un entraînement complet. Avant le smoke, faire un contrôle RAM immédiat et appliquer les garde-fous de la configuration; annuler si moins de 1 Gio est disponible. La plausibilité statistique doit être mesurée avec le validateur v2.2 sans le modifier. B/C restent bloqués.
