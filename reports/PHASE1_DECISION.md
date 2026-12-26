# Décision — phase 1 v4 et préparation E5

1. **E5 est techniquement compatible avec E1** si l'ordre est : décodage E5 en natif, puis E1 vers l'espace du critic; l'inverse suit le chemin inverse. Les tests de petits tenseurs couvrent signé, égalités, ordre et gradients.
2. E5 peut paramétrer les sept groupes déclarés (Forward/Backward Packet Length, Packet Length, Fwd IAT, Bwd IAT, Active, Idle). Elle ne couvre pas Flow IAT et ne doit pas être présentée comme solution à cette règle.
3. E5 peut réduire les inversions d'ordre des sept triplets, mais ne traite pas les violations non négatives, les deux bornes avec sentinelle, les 12 contrôles directionnels, les 177 écarts de relations empiriques ou les valeurs hors support.
4. **Les corrections justifient un prototype A v5 isolé**, pas encore un entraînement long : il faut intégrer réellement les têtes E5, garder quantification coordonnée monotone, suivre les états par classe et vérifier les tests de bout en bout.
5. **Ressources :** après lecture contrôlée par chunks, la RAM libre est environ 2,43 Gio (mesure observée autour de 2,3–2,5 Gio). Un smoke court est raisonnablement envisageable avec batch petit, réservoir train_fit borné et arrêt RAM à 1 Gio; 100 échantillons/classe et validation complète devront être précédés d'une nouvelle mesure. Entraînement v5 interdit pendant cette phase.

Prochaine opération au meilleur rapport coût/progrès : assembler une architecture v5 sans entraînement, la vérifier sur petits lots synthétiques et un micro-lot train_fit, mesurer l'effet du GP sans optimizer step, puis seulement envisager un smoke après contrôle RAM. B/C restent bloqués.
