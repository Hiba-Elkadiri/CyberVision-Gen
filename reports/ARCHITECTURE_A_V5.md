# Architecture A v5 (prototype, non entraîné)

Le module isolé `src/models/conditional_wgan_gp_hybrid_v5.py` conserve une architecture WGAN-GP conditionnelle MLP. Le générateur reçoit bruit latent et label, possède une tête E2 pour quatre drapeaux et des têtes conjointes E5 séparées de la tête continue libre. Les sept groupes E5 excluent Flow IAT. La sortie critic est la représentation E1 des 61 features; `native_output` reconstruit les unités natives et binarise les flags.

Pour les cinq triplets mixtes (min/max entiers, moyenne continue), l'ancre est quantifiée entière; les écarts séparés utilisent `delta = 1 + STE(round(softplus(raw)))`, donc ne tombent pas à zéro; l'état 3 place la moyenne via une proportion sigmoid stricte entre min/max. Les états 0, 1 et 2 partagent explicitement les valeurs requises. Active/Idle utilisent des écarts continus et les mêmes états conjoints.

La quantification est intégrée dans la passe avant, pas appliquée après génération. Les gradients STE restent approximatifs et biaisés. Les ancres E5 sont décodées en natif avant E1; l'ordre est donc une propriété du natif. Les échelles E1 différentes n'imposent pas l'ordre entre colonnes. Les têtes et règles de signes hors triplets restent expérimentales. Aucun entraînement n'a eu lieu.
