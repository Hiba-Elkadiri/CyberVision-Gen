# CyberVision Gen — Architecture proposée pour Conditional WGAN-GP B v2

## Statut

Conception statique. Code v1, A0/B, checkpoints, données et configurations actives restent inchangés. Aucun test, entraînement ou génération n'a été lancé. La configuration v2 est une proposition et ne doit pas encore être utilisée.

## Profil d'entrée

Le MLP conditionnel WGAN-GP de départ produit 61 caractéristiques après déduplication:

- Fwd Header Length.1 → Fwd Header Length;
- Avg Fwd Segment Size → Fwd Packet Length Mean;
- Avg Bwd Segment Size → Bwd Packet Length Mean.

Reconstruire un profil 61D et ajuster un nouveau scaler sur le train uniquement. Ne pas supprimer seulement trois entrées à l'exécution en conservant le scaler 64D v1. Garder le mapping des aliases pour la traçabilité.

## Changements à concevoir dans plausibility_penalties.py

1. Ajouter un chargeur de schéma v2 qui valide la version, l'unicité et la partition exacte des 61 features en 33 entières, 28 continues et zéro booléen.
2. Convertir une seule fois les sorties standardisées vers les unités d'origine en float64: x=z*scale+mean. Le validateur reçoit les unités CICFlowMeter natives.
3. Retirer les pénalités d'égalité entre sorties: supprimer les aliases du vecteur; garder les relations Subflow=Total en monitors uniquement.
4. Conserver nonnegative, bounds, ordered min/mean/max et ajouter les penalties des compteurs d'événements ≤ paquets après fixtures validées.
5. Retourner les losses par famille et variable, les masques et la contribution pondérée séparément.

### Candidate principale pour l'intégralité

Pour une feature entière j, x_j=mu_j+s_j z_j est sa valeur native, q_j son quantum entier natif (proposé 1), r_j=s_j/q_j, r_eff=max(r_j,r_floor), avec r_floor positif et configurable:

P_int,j(x_j)=sin²(pi*x_j/q_j)/r_eff
L_int=mean_j P_int,j.

Ne pas normaliser x dans la phase sinusoidale: cela déplacerait les zéros hors de la maille entière. Si r_j≥r_floor, alors dP_int,j/dz_j=pi sin(2 pi x_j/q_j), donc |gradient|≤pi et indépendant de s_j. Si r_j<r_floor, la dérivée est réduite d'un facteur r_j/r_floor. Les valeurs autorisées restent les multiples entiers du quantum.

Limites: gradient nul aux entiers (minimum attendu) et demi-entiers (maximum périodique, possible stagnation); la loss scalaire par feature décroît quand une unité standardisée représente beaucoup de quanta. Suivre losses/gradients par feature, étudier r_floor/poids et calculer la phase en float64.

### Alternative: distance au plus proche entier

Poser u_j=x_j/q_j, k_j=round(u_j) détaché du graphe, d_j=|u_j-k_j|, puis P_dist,j=Huber_tau(d_j/r_eff). C'est la distance à la maille entière en échelle standardisée. Elle est continue mais présente une cuspide au demi-entier. Un k détaché rend le gradient utile par morceaux; le backward de round ne doit pas être utilisé. Tester aux entiers, demi-entiers et de part et d'autre des ties. Ne pas choisir par la seule valeur de loss.

## Autres familles proposées

- Non-négativité: rho_tau(-x_j/q_j), q_j=max(IQR_train,beta*scale_train,q_floor); masquer seulement la cellule sentinelle concernée.
- Bornes: rho_tau((lo-x)/q) et rho_tau((x-hi)/q); port [0,65535], fenêtre initiale -1 ou [0,65535].
- Min/mean/max: rho_tau((min-mean)/q) + rho_tau((mean-max)/q), q=max scale robuste du triplet. Pour Flow IAT Min=-1, masquer seulement le premier terme.
- Compteurs: rho_tau((count-upper)/q) avec non-negativité; les flags sélectionnés sont des compteurs d'occurrences.
- Égalités: aucune pénalité entre sorties. Les trois aliases sont retirés et les quatre relations Subflow/Total restent des monitors par classe.

## Équilibre et instrumentation dans train_model_b.py

Une loss et la norme de son gradient ne sont pas la même mesure. Sur un probe déterministe par époque, calculer pour l'adversarial et chaque famille:

- loss brute, poids et contribution pondérée;
- gradient L2 envers sorties standardisées de G;
- gradient L2 envers paramètres de G;
- normes avant/après poids et ratio à l'adversarial avec epsilon;
- cosinus entre gradient pondéré et adversarial;
- NaN/Inf et sous-losses par feature.

Le probe ne met pas à jour l'optimiseur. Utiliser autograd.grad seulement le temps des mesures, retenir puis libérer le graphe; mesurer coût mémoire et temps. Les taux de violation du dernier batch et du probe train-monitor sont deux valeurs séparées, par classe. Un taux de dernier minibatch n'est pas une moyenne d'époque.

Poids initiaux candidats: 1.0 par famille après normalisation; aucune égalité. Ne pas régler automatiquement dans le premier essai. Alertes configurables candidates: ratio <0.01 ou >10 pendant trois probes consécutifs; elles ne sont pas des constantes universelles. Une étude future peut comparer poids fixes à une pondération inverse-EMA bornée, désactivée par défaut.

Définir un monitor déterministe stratifié à partir du train, exclu des mises à jour générateur/critic et du fit du nouveau scaler; consigner seed et effectifs. Il ne remplace pas le test réel indépendant.

## Sentinelles et validateur

Flow IAT Min=-1 reste non résolu. Masquer seulement sa cellule aux pénalités de nonnegative et au sous-terme Flow IAT Min≤Flow IAT Mean. Garder son contrôle integer, Flow IAT Mean≤Flow IAT Max et toutes les autres règles de ligne. Init Window=-1 masque seulement nonnegative/bounds de ses propres cellules. Surveiller la fréquence par classe, avec 2 308 comme référence train actuelle. Pas de correction automatique.

Le validateur v2 sépare invalidités dures, occurrences sentinel et monitors empiriques. Les relations Subflow/Total ne rendent pas une ligne invalide et ne rentrent pas dans la loss.

## Préparation avant un entraînement futur

1. Dédupliquer les aliases et créer un scaler train-only pour les 61 features.
2. Vérifier unités, types, quantums, sentinelles, dimension et hashes A0/B.
3. Implémenter dans les nouveaux fichiers v2, puis suivre model_b_v2_test_plan.md.
4. Après nouvelle revue seulement, exécuter un smoke test train-only; l'entraînement nécessite une validation distincte.
5. Enregistrer config, seed, sources, losses, gradients, violations et checkpoints v2 sous des chemins distincts.

Aucune de ces étapes d'implémentation/test/entraînement/génération n'a été exécutée ici.
