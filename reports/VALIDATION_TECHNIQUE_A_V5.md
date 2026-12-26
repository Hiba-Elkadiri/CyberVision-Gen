# Validation technique A v5 — état partiel

Le décodeur mixte a été remplacé par une paramétrisation qui couple ancre, état, delta entier positif et ratio continu. Les deux groupes continus gardent des écarts natifs softplus. Le module contient aussi les variantes de GP mixte et GP limité aux indices continus. Le test `tests/models/test_hybrid_v5_technical.py` couvre les sept états/triplets, l'ordre natif, l'intégralité des coordonnées déclarées entières, le pipeline 61D→8×8, les flags, les gradients, les seeds et le validateur.

Résultat réel de cette session : la première collecte pytest a échoué sur une faute de syntaxe dans le nouveau test. La faute a été corrigée. La RAM était ensuite à 0,91 puis 0,92 Gio, sous le seuil de sécurité d'1 Gio ; les tests n'ont pas été relancés. Le test corrigé et le nouveau chemin mixte ne sont donc **pas validés par exécution**. Aucun échec fonctionnel n'est caché : les assertions attendent leur première exécution.

E1/E2 et les helpers matrice/validateur existants n'ont pas été modifiés. Aucun checkpoint, v3/v4, `train_monitor` ou `test.csv` n'a été touché. Aucun entraînement/optimizer step.
