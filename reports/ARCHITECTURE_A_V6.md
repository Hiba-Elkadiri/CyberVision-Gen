# Architecture cible A v6 — proposition isolée

## Blocs conservés

- Générateur et critic MLP conditionnels WGAN-GP, condition classe.
- E1 asinh signé pour les variables continues; échelles ajustées uniquement sur train_fit.
- E2 quatre flags Bernoulli avec décodage natif strict binaire.
- E5 conjoint sur ses sept groupes déjà supportés; ancre native, état 4 classes et écarts. Quantification entière STE alignée sur les types des coordonnées.
- Mapping facultatif 61D→8×8 avec masque des 3 cases de padding, uniquement pour visualisation/ablation.

## Têtes sélectives envisagées

1. **Grandeurs P** : tête non négative native pour longueurs de paquets, stats de longueur/variance, comptes et octets. Domaine construit dans la passe avant, pas par réparation. Les sorties entières STE s'appliquent aux coordonnées entières.
2. **Destination Port** : tête discrète bornée dans [0,65535], avec étude catégorielle ou quantificateur ordinal; pas de clipping de sortie.
3. **Ambiguës A** : Flow Duration, Flow IAT, taux globaux, headers, `act_data_pkt_fwd` et `min_seg_size_forward` restent des sorties signées E1; aucune Softplus globale.
4. **Sentinelles S** : tête de modalité séparée candidate pour les valeurs -1, sans label sémantique. Fenêtre TCP et Flow IAT Min ont des mécanismes distincts et des taux train_fit distincts. La modalité -1 conserve l'intégralité; le reste passe par la tête de valeur.
5. **Flow IAT** : ne pas l'ajouter au E5 strict courant. Une éventuelle tête jointe de Flow IAT doit encoder état normal vs atypique/sentinelle et paramètres conjoints natifs. En état ordinaire, min/mean/max ordonnés; en état atypique, préserver les signes sans imposer l'ordre. La proportion d'états doit être évaluée par classe sur train_fit et aucune sentinelle ne doit être interprétée sans preuve.

## Critic et évaluation

Le critic reçoit l'encodage E1/E2 des 61 sorties. GP mixte classique interpole les coordonnées discrètes; une variante sur les seules coordonnées continues est à comparer, sans la choisir par loss seule. L'évaluation doit conserver le validateur v2.2 strict inchangé, tout en publiant séparément une analyse des contraintes P/A/S/E. Aucun taux « valide » ne doit être recalculé avec des règles assouplies.

## Pourquoi v6 n'est pas codé dans cette décision

L'architecture est techniquement formulable, mais la policy admet des signatures v2.2 contradictoires, des valeurs négatives rares dans des features P et des états sentinelles sans sémantique. Implémenter tout de suite nécessiterait de décider si ces lignes rares deviennent une classe anomalie, sont apprises comme modalité, ou restent dans la distribution normale. Ces choix changent les objectifs et les taux d'échantillonnage. Les faire sans décision documentée risquerait de supprimer implicitement des données ou d'inventer une loi. La prochaine étape doit fermer ces décisions puis figer un protocole avant d'ajouter le code.
