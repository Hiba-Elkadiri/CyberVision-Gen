# Résultats expérimentaux — smoke hybride v3 (61D)

**Statut : pilote technique, pas une évaluation scientifique de convergence.** Modèles conditionnels MLP A/B/C entraînés depuis zéro, architecture E1+E2, deux updates générateur et deux updates critic par modèle sur un réservoir de train_fit plafonné à 256 lignes par classe. Le calibrage E1 provient d’un réservoir uniforme de 50 000 lignes de train_fit; aucune valeur de train_monitor n’a servi à ajuster les échelles. Aucun checkpoint historique n’a été chargé.

## Environnement et calcul

Python 3.13.2, PyTorch 2.10.0+cpu, sans CUDA; 4 cœurs physiques/8 logiques; RAM disponible de 1,51 à 2,89 Gio pendant les mesures. Le scan train_fit était chunké et n’a pas chargé le fichier de 2,05 Go en mémoire. Le temps mesuré par le runner pour les six pas d’optimisation totalisés est 2,87 s; il n’inclut pas le scan de préparation du réservoir. Cette mesure très courte ne peut pas être extrapolée de manière fiable à un entraînement complet.

E1, échelles de smoke calculées sur l’échantillon train_fit de 50 000 :

| Feature | s |
|---|---:|
| Flow Bytes/s | 735 556,6257 |
| Fwd Header Length | 1 008 |
| Flow Duration | 142 298 |

Ces valeurs sont une illustration des échelles complètes enregistrées dans l’historique; elles remplacent les échelles provisoires du test 256 lignes. Elles sont propres à ce smoke, pas un choix définitif.

## Pertes observées

| Modèle | Critic loss step 1→2 | GP step 1→2 | G adversarial step 1→2 | Losses B (non-négativité / intégralité / bornes / ordre) |
|---|---:|---:|---:|---|
| A | 9,3593 → 9,1572 | 0,9335 → 0,9359 | -0,1102 → -0,1069 | sans objet |
| B | 9,3593 → 9,1572 | 0,9335 → 0,9359 | -0,1102 → -0,1068 | 0,000186→0,000112 / 0,380105→0,379483 / 0,000001→0,000002 / 0,000021→0,000037 |
| C | 9,3194 → 9,1384 | 0,9310 → 0,9341 | -0,0969 → -0,1222 | sans objet |

Les gradients générateur étaient finis et non nuls. Ces deux points par modèle sont trop peu nombreux pour évaluer une tendance, une stabilité ou une convergence.

## Sorties et validité

Chaque variante a produit 60 lignes (5 par classe pour les 12 classes), 61 features, quatre flags strictement 0/1 et matrices 8×8 avec 61 cases actives + 3 cases masquées. Les trois variantes ont 0 valeur non finie, 0 flag non binaire, 0 doublon exact interne et 0 doublon exact détecté contre train_fit.

| Modèle | Lignes invalides selon validateur dur | Hits non exclusifs : intégralité | non-négativité | ordre triplets | bornes + sentinelles bornées |
|---|---:|---:|---:|---:|---:|
| A | 60/60 (100 %) | 1 560 | 1 358 | 329 | 96 |
| B | 60/60 (100 %) | 1 560 | 1 376 | 332 | 92 |
| C | 60/60 (100 %) | 1 560 | 1 363 | 324 | 99 |

Une ligne peut enfreindre plusieurs règles; les hits ne s’additionnent pas en nombre de lignes distinctes. Les valeurs hors de l’intervalle min/max train_fit sont un moniteur empirique (pas une règle dure) : A 2 239/3 660 (61,17 %), B 2 254/3 660 (61,58 %), C 2 267/3 660 (61,94 %). Avec 5 lignes par classe, ces proportions sont très instables. Le validateur signale aussi des sentinelles candidates aux bornes autorisées, sans leur attribuer de sens sémantique.

## Conclusion

Le pipeline de bout en bout — entraînement technique court, génération, matrice/table et contrôle — fonctionne. La qualité des sorties est insuffisante : aucune ligne n’est valide et les mises à jour sont trop peu nombreuses pour interpréter les losses. Les échantillons ne sont pas utilisés pour l’évaluation de classification. Ne pas augmenter artificiellement la validité par réparation et ne pas annoncer ces sorties comme données synthétiques utiles.
