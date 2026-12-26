# A v6 — protocole expérimental définitif

Date : 19 décembre 2026  
Statut : protocole documentaire; aucun code v6, test, entraînement ou génération n'a été lancé.

## 1. Décision scientifique en bref

**GO conditionnel pour l'implémentation isolée d'A v6; aucun GO d'entraînement n'est accordé par ce document.** La conception est cohérente à condition de fermer les contradictions ainsi :

1. Conserver E5 sur les trois triplets de longueur de paquet et sur Active/Idle; suspendre E5 sur Fwd IAT et Bwd IAT; Flow IAT reste exclu du E5 actuel.
2. Traiter `-1` comme une modalité observée candidate, sans lui donner de sens métier. Distinguer cette valeur exacte des autres négatifs.
3. Contraindre nativement uniquement les domaines P définis ci-dessous; garder les features A signées. Les valeurs réelles atypiques ne sont ni supprimées ni réparées.
4. Publier deux rapports indépendants : l'audit qualifié P/A/S/E et le résultat strict du validateur v2.2 inchangé. Ne jamais les résumer en un taux commun.
5. Pour Destination Port, prototyper une tête entière bornée à gradient droit et comparer son support/fréquences à une tête discrète; le choix ne sera confirmé qu'après cette comparaison.

Le v2.2 continue donc à pouvoir classer invalide une sortie qu'A v6 considère conforme à P/A/S/E, notamment à cause de ses règles de signe sur des features A. C'est une différence de portée documentée, pas une raison pour assouplir son schéma.

## 2. Arbitrage E5 et IAT

E5 représente un état d'égalité (les quatre combinaisons d'égalité possibles) et des écarts, puis reconstruit les valeurs natives. Cette représentation impose un ordre min ≤ moyenne ≤ max. Elle ne doit donc être appliquée qu'aux familles où cet ordre est justifié et où l'encodage des valeurs réelles ne force pas une interprétation des observations atypiques.

| Triplets | Décision v6 | Justification et contrôle |
|---|---|---|
| Fwd Packet Length Min/Mean/Max | E5 retenu | Résumé cohérent de longueurs; conserver les états d'égalité observés. |
| Bwd Packet Length Min/Mean/Max | E5 retenu | Même justification; vérifier encodage/décodage et fréquences par classe sur train_fit. |
| Min Packet Length / Packet Length Mean / Max Packet Length | E5 retenu | Même justification; moyenne et extrema restent dans leur unité native. |
| Active Min/Mean/Max | E5 retenu, tête entièrement continue | Ordre défini par les statistiques; permettre égalités exactes, aucun écart strict obligatoire. |
| Idle Min/Mean/Max | E5 retenu, tête entièrement continue | Même décision et mêmes critères qu'Active. |
| Fwd IAT Min/Mean/Max | E5 suspendu | Min négatif existe dans train_fit, dont des `-1` non confirmés; la provenance de certaines valeurs n'est pas résolue. Pas d'ordre architectural forcé en v6 initial. |
| Bwd IAT Min/Mean/Max | E5 suspendu | Les données auditées ne montrent pas de négatif pour le triplet, mais l'ambiguïté sémantique de famille et la contradiction de la politique existante empêchent de justifier un traitement différent du Fwd IAT avant analyse spécifique. |
| Flow IAT Min/Mean/Max | Exclu de l'E5 actuel | Les négatifs observés, le candidat `Flow IAT Min=-1` et les inversions de v5 sont non résolus. La moyenne négative de v5 explique les 60 inversions observées; ce n'était pas un défaut de décodage E5. |

Les fréquences des quatre états E5 seront estimées par classe depuis `train_fit` uniquement et confrontées aux tables d'audit déjà créées. Une égalité fréquente reste explicitement représentable; les écarts positifs ne sont utilisés que dans les états qui l'exigent. Aucun ordre entre familles différentes, ni égalité Subflow/Total, ne sera ajouté comme contrainte dure.

## 3. Politique des signes, sentinelles et 61 features

### 3.1 Modalités `-1`

Les audits natifs train_fit utilisent le seuil de négativité `x < -1e-6`, pour ne pas confondre résidus de reconstruction float64 et négatifs substantiels. Ils rapportent : Flow IAT Min 2 185 négatifs, dont 2 079 exactement `-1`; Init_Win_bytes_forward 509 521 `-1` (32,0647 %); Init_Win_bytes_backward 727 740 `-1` (45,7975 %). La sémantique officielle de ces codes n'est pas prouvée par la version CICFlowMeter historique, inconnue.

| Feature | Politique exacte proposée | Ce qui n'est pas conclu |
|---|---|---|
| Flow IAT Min | Branche distincte pour la modalité native `-1`; l'encodeur reconnaît cette modalité par proximité à `-1` dans la tolérance numérique documentée (1e-6), cohérente avec les résidus d'inverse-scaler. Toutes les autres valeurs, y compris les négatifs hors tolérance, restent dans une branche de valeur signée. Estimer le taux conditionnel par classe sur train_fit. | Ne pas appeler `-1` valeur manquante, zéro durée, ni sentinelle officielle; ne pas traiter `-2…` comme `-1`. |
| Init_Win_bytes_forward | Modalité native `-1` reconnue avec la tolérance numérique documentée; branche ordinaire entière bornée candidate `[0,65535]`; autres négatifs éventuels conservés dans une branche anomalie signée séparée et rapportés, jamais convertis en `-1`. La tolérance sert uniquement à absorber l'erreur d'inverse-scaler autour du code -1; elle ne s'étend pas aux autres négatifs. | Le schéma local autorise `-1` et `[0,65535]`, mais cela ne confirme pas le sens dans l'export CIC historique. |
| Init_Win_bytes_backward | Même politique, indépendante de la variable forward et de son taux. | Pas d'égalité, de dépendance imposée, ni de sens métier ajouté. |

Le décodeur émet la modalité native `-1` exactement lorsque la branche candidate est choisie; l'autre branche émet sa valeur décodée. Il s'agit d'une génération native à deux composantes, pas d'une correction post-génération. Les décisions de modalité peuvent employer une relaxation straight-through pendant l'apprentissage, mais le rapport doit mesurer l'écart entre sortie relaxée et modalité effectivement décodée. Aucune modalité ne doit être fusionnée avec les négatifs hors `-1`.

### 3.2 Table de représentation des 61 features

Les catégories principales sont mutuellement exclusives : P = 37 features, A = 22 features et S-only = 2 features. S est aussi un **marquage superposé** sur Flow IAT Min; cette sentinelle reste dans le groupe A signé pour toutes ses valeurs autres que le token exact `-1`. Ce décompte couvre les 61 variables du profil.

| Groupe | Features | Représentation A v6 proposée |
|---|---|---|
| P — comptes/longueurs entiers (14) | `Bwd Packet Length Max`, `Bwd Packet Length Min`, `Fwd Packet Length Max`, `Fwd Packet Length Min`, `Max Packet Length`, `Min Packet Length`, `Subflow Bwd Bytes`, `Subflow Bwd Packets`, `Subflow Fwd Bytes`, `Subflow Fwd Packets`, `Total Backward Packets`, `Total Fwd Packets`, `Total Length of Bwd Packets`, `Total Length of Fwd Packets` | Sortie native ≥ 0; entier par STE avec zéro atteignable. Les égalités entre Subflow et Total restent E, pas P. (14 variables). |
| P — statistiques continues de longueurs et dispersion (8) | `Average Packet Size`, `Packet Length Mean`, `Packet Length Std`, `Packet Length Variance`, `Bwd Packet Length Mean`, `Bwd Packet Length Std`, `Fwd Packet Length Mean`, `Fwd Packet Length Std` | Sortie native ≥ 0; transformation monotone/positive, remise à l'échelle robuste ajustée train_fit; variance reste ≥ 0. |
| P — débits directionnels (2) | `Fwd Packets/s`, `Bwd Packets/s` | Sortie native ≥ 0. Définition de taux directionnel et absence de négatifs train_fit soutiennent ce domaine; pas de relation déterministe ajoutée avec autres colonnes. |
| P — statistiques Active/Idle (8) | `Active Min`, `Active Mean`, `Active Max`, `Active Std`, `Idle Min`, `Idle Mean`, `Idle Max`, `Idle Std` | Sorties continues ≥ 0; E5 sur les deux triplets min/mean/max, écarts autorisant zéro. |
| P — indicateurs de flags (4) | `SYN Flag Count`, `Fwd PSH Flags`, `PSH Flag Count`, `URG Flag Count` | Sortie binaire native {0,1}, selon le profil CIC-IDS2017 sélectionné et le validateur courant. C'est une contrainte de représentation du dataset étudié, pas une affirmation que tout compteur de drapeaux réseau est universellement binaire. Aucune égalité entre colonnes de flags. |
| P — port (1) | `Destination Port` | Entier borné [0,65535], sans clipping; tête dédiée comparée selon §4. |
| A — durées/IAT entiers (7) | `Flow Duration`, `Fwd IAT Min`, `Fwd IAT Max`, `Fwd IAT Total`, `Bwd IAT Min`, `Bwd IAT Max`, `Bwd IAT Total` | E1 signé + STE entier quand déclaré entier. Aucune projection positive; E5 suspendu sur les triplets IAT. (7 variables.) |
| A — IAT continus (8) | `Flow IAT Min`, `Flow IAT Mean`, `Flow IAT Max`, `Flow IAT Std`, `Fwd IAT Mean`, `Fwd IAT Std`, `Bwd IAT Mean`, `Bwd IAT Std` | E1 signé. Flow IAT Min a en plus la modalité S `-1`; aucune contrainte d'ordre Flow/Fwd/Bwd IAT en A v6 initial. (8 variables.) |
| A — taux globaux signés (2) | `Flow Bytes/s`, `Flow Packets/s` | E1 signé; conserver la cohérence calculée avec durée négative comme observation, ne pas forcer l'identité arithmétique en loss à ce stade. |
| A — champs CIC ambigus (5) | `Bwd Header Length`, `Fwd Header Length`, `Down/Up Ratio`, `act_data_pkt_fwd`, `min_seg_size_forward` | Signé; STE entier pour ceux déclarés entiers. Les anomalies d'en-tête extrêmes et les rares négatifs restent signalés, pas appris comme domaine physiquement établi. |
| S-only — fenêtres initiales (2) | `Init_Win_bytes_forward`, `Init_Win_bytes_backward` | Modalité native `-1` séparée (reconnaissance avec la tolérance numérique documentée); branche entière ordinaire bornée candidate `[0,65535]`; toute valeur observée hors ces branches bloquerait le smoke jusqu'à arbitrage, et ne serait pas réparée. |

**Décompte de l'inventaire :** P = 37 features, A = 22 features, S-only = 2 features. Flow IAT Min reçoit en plus le marqueur S exact; les catégories sont autrement disjointes. Les groupes du tableau couvrent les 61 colonnes.

### 3.3 Cohérence physique et données réelles

La table exacte des supports et la provenance native train_fit indiquent zéro négatif au seuil `-1e-6` pour les features P vérifiées dans les tableaux de provenance (par exemple variance, longueurs, comptes sélectionnés, débits directionnels, Min Packet Length, port et flags). Les minima proches de zéro de certaines colonnes dans la table standardisée sont des résidus numériques, pas des négatifs natifs substantiels. Destination Port train_fit est observé dans [0,65534]; le domaine protocolaire reste [0,65535].

- **Longueurs de paquet, octets et paquets :** non-négativité découle de la définition de taille/compte; intégralité seulement pour les champs de comptage déclarés entiers.
- **Variance :** non-négative par définition mathématique. Les stats packet-length sont des moments/écarts sur longueurs non négatives; leur domaine positif est justifié.
- **Flags :** le domaine {0,1} correspond au profil observé et aux colonnes sélectionnées; les compteurs de drapeaux ne doivent pas servir à inventer des égalités universelles.
- **Destination Port :** le champ est un identifiant de port 16 bits, d'où entier [0,65535]. Une valeur synthétique hors domaine est clairement invalide.
- **Headers, durée Flow, IAT, taux globaux, `act_data_pkt_fwd`, `min_seg_size_forward` :** signes négatifs rares et provenance de l'exporteur non élucidée; ils restent A, même si le v2.2 strict applique une règle plus large. Les 64 Flow Duration négatives expliquent arithmétiquement les 64 Flow Packets/s négatifs; cela explique le signe du débit, pas l'origine de la durée.
- Aucun négatif observé dans train_fit n'est déclaré valide par sa seule présence. Aucune valeur n'est supprimée ou corrigée. Si une future lecture train_fit révèle un négatif substantiel dans une feature classée P, l'implémentation et le smoke sont suspendus jusqu'à l'audit de cette contradiction; le flux source reste intact.

## 4. Destination Port — choix de représentation

| Option | Avantages | Limites/risques | Décision |
|---|---|---|---|
| Softmax 65 536 modalités | Domaine exact; traite les ports comme catégories nominales; pas de fausse proximité entre ports adjacents. | Tête et logits lourds; classes extrêmement clairsemées; données par classe insuffisantes pour calibrer toutes les modalités; échantillonnage catégoriel discret peut réduire la qualité des gradients. | Baseline de comparaison si ressources le permettent, pas choix automatique. |
| Entier borné par quantification STE d'une sortie continue bornée | Faible coût mémoire; gradient utile; sortie entière et domaine borné par construction, sans clipping. | Considère implicitement les ports comme ordonnés; saturation sigmoidale/STE peut déformer les queues et concentrer des valeurs; le critic peut voir une géométrie arbitraire. | Candidat principal pour prototype isolé, sous réserve de comparaison des fréquences/modalités et d'une vérification de gradient. |
| Décodage hiérarchique (16 bits conditionnels) | Coût de sortie faible; représente tous les ports exactement sans 65k logits; domaine assuré par codage. | Corrélations entre bits difficiles; biais induit par l'ordre des bits; ST catégoriel et critic augmentent la complexité. | Ablation recommandée si le STE ordinal perd la diversité ou les fréquences de ports. |

Le choix final exige fidélité des fréquences globales et par classe, cardinalité, diversité, validité [0,65535], doublons et stabilité des gradients. Il ne sera pas choisi pour la seule simplicité ou parce qu'il fait passer la contrainte.

## 5. Deux évaluations séparées

Le validateur v2.2, son code, son JSON de règles et ses seuils restent absolument inchangés. Chaque export A v6 reçoit deux fichiers de résultats distincts.

### Rapport qualifié P/A/S/E

Dénominateur toujours indiqué (total et par classe) : nombre de lignes synthétiques effectivement produites.

- **P — contraintes physiques/représentationnelles :** nombre et pourcentage de lignes respectant toutes les contraintes P simultanément, puis résultats par règle/feature. P comprend finitude, non-négativité et intégralité des features P, binarité des quatre flags, domaine Destination Port et ordre des cinq familles E5 retenues. Toute règle P manquante invalide la ligne P.
- **A — anomalies/ambiguïtés :** lignes et occurrences par feature avec valeur hors domaine attendu ou négatif ambigu; minimum, quantiles, maximum et fréquence par classe. A n'est jamais déclaré « valide » par une tolérance rétrospective. Les cas A ne sont pas fusionnés avec le compte P.
- **S — modalités candidates :** nombre exact de `-1` séparément pour chacun des trois champs, fréquence par classe, et nombre de valeurs négatives autres que `-1`. Un `-1` candidat est reporté comme modalité non interprétée, pas comme violation réparée ou donnée manquante. Les contrôles indépendants restent actifs.
- **E — moniteurs empiriques :** violations/écarts, dénominateur applicable, par relation et par classe (p. ex. Subflow/Total, compte ≤ paquets si conservé comme audit). E n'affecte ni le compte P ni le v2.2 strict.
- Dans toutes les sections : non-finis, doublons internes, doublons exacts train_fit, marges des distributions et proportions/modalités sont publiés séparément.

### Rapport v2.2 strict

Rapporter le taux et le nombre de lignes valides/invalides selon le validateur, chaque règle par feature/classe, les sentinelles non résolues comme le validateur les compte et les moniteurs non durs séparément. Inclure version/hash des fichiers de règles pour prouver l'absence de changement. Le score n'est pas recalculé à partir de P/A/S/E.

Résultat de référence connu : le diagnostic A v5 avait 60/60 invalides au v2.2, malgré 0 violation entière, 0 binaire, 0 non-fini; il avait 529 violations de non-négativité, 8 cas Flow IAT Min négatifs non égaux à `-1`, 60 violations d'ordre du triplet Flow IAT et une borne de port. Les 223 moniteurs empiriques n'étaient pas des règles dures. Ce résultat reste historique et n'est pas reclassé.

## 6. Architecture et apprentissage

- Générateur et critic MLP conditionnels WGAN-GP, classe parmi les 12 identifiants canoniques; mêmes conditions de classe à travers les comparaisons.
- E1 signé pour les sorties A; paramètres de mise à l'échelle ajustés uniquement sur train_fit. Ne jamais adapter le scaler aux générations.
- E2 séparé pour les quatre flags; sortie binaire native en forward et relaxation STE documentée pendant le backward.
- Têtes P natives : positives non négatives, STE entier pour les compteurs et minima/maxima entiers concernés; E5 conserve les égalités sans imposer d'écart strict quand les valeurs sont égales.
- Sentinelles : branches candidates à sortie exacte décrites en §3; autres négatifs jamais recodés comme `-1`.
- Destination Port : comparaison tête STE bornée vs hiérarchique; les poids/états réellement choisis seront consignés dans la config expérimentale versionnée.
- Padding 8×8 n'est pas une représentation d'apprentissage par défaut : la matrice est un encodage visuel sans voisinage physique. Le critic/générateur tabulaire reste primaire.

### Gradient penalty

Le critic reste Wasserstein avec gradient penalty. La condition de classe est maintenue fixe pendant l'interpolation réel/faux. Pour les sorties hybrides, la comparaison primaire porte sur une interpolation du vecteur de critic en espace d'entrée normalisé et sur la norme du gradient par rapport à la relaxation pré-quantifiée; toutes les opérations STE et masques sont explicites. Avant entraînement, vérifier sur fixtures que les gradients traversent toutes les têtes attendues, sont finis et non nuls lorsque le cas le prévoit.

Comme les dimensions binaires/entières n'ont pas une métrique euclidienne native, le rapport de chaque run doit identifier exactement les coordonnées incluses dans la norme GP. Une variante GP sur toutes les coordonnées du critic peut être une ablation technique, mais ne sera pas choisie par la seule baisse de loss. Suivre norme GP, normes de gradients par tête, pertes Wasserstein et stabilité numérique. Si les deux définitions donnent une forte divergence de gradients ou si les catégories n'ont pas de gradients fiables, ne pas smoke : revoir le choix GP d'abord.

## 7. Données, génération et reproductibilité

1. Entraîner exclusivement sur `train_fit`; aucune lecture de `train_monitor` ou `test.csv` pour fit, choix d'hyperparamètres, sélection de checkpoint ou génération.
2. Ajuster toutes les transformations, fréquences de modalités/sentinelles et paramètres de représentation sur train_fit seulement; conserver les 12 classes présentes et le mapping label explicite.
3. Pré-enregistrer seed, configuration complète, versions, ordre des 61 features, états E5, branche Destination Port, GP, batch, nombre d'updates et chemins neufs.
4. Pour le premier diagnostic après smoke : 5 sorties par classe = 60 lignes, seed de génération distincte de la seed d'entraînement; checkpoint neuf, chargement en lecture seule, aucun post-traitement ni réparation.
5. Vérifier ordre des 61 colonnes, labels, forme, finitude, intégralité, binarité, branches `-1`, bornes et égalités. Exporter les valeurs natives exactes et métadonnées de checkpoint/hash.
6. N'utiliser train_fit pour le contrôle de doublons et les références descriptives. Ne pas toucher aux artefacts v3/v4/v5.

## 8. Critères d'acceptation et d'arrêt

### Conditions avant autorisation d'un smoke

Le smoke ne peut être lancé que si toutes les conditions suivantes sont documentées :

- revue indépendante de la table P/A/S et confirmation que chaque feature P a un support train_fit compatible au seuil natif `-1e-6`; un conflit substantiel suspend la mission, sans nettoyer les lignes;
- E5 limité aux cinq triplets retenus; tests futurs couvrant égalités, signed anchors, batch 1 et tailles usuelles, gradients et round-trip, sans tests exécutés dans la mission présente;
- sentinelles exactes, branches autres négatifs, fréquence par classe, mapping des labels et code de décodage spécifiés sans conversion silencieuse;
- stratégie Destination Port et définition GP consignées dans une config neuve; gradients finis vérifiés sur petites fixtures;
- pipeline prouvé train_fit-only; aucun chemin de lecture test/monitor;
- sorties/versioning neufs, intégrité/hash des anciens artefacts vérifiable;
- contrôle mémoire juste avant lancement : un seul thread CPU, batch ≤ 8, plafond ≤ 40 updates générateur, réserve libre initiale ≥ 2 Gio; arrêt si disponible tombe sous 1,5 Gio ou si NaN/Inf apparaît. Ces seuils sont des garde-fous initiaux pour l'environnement CPU observé, à réduire si les mesures réelles le demandent;
- approbation explicite du smoke après la revue des résultats techniques. Ce rapport ne vaut pas cette approbation.

### Réussite technique du smoke

- Toutes les losses et gradients suivis sont finis; critic et générateur changent effectivement de poids; checkpoint neuf se recharge et correspond à la config/hashes.
- Décodage natif sans réparation; 60 lignes attendues, dimensions et labels corrects.
- Zéro violation P sur les contraintes par construction (et si une violation apparaît, arrêt/diagnostic; aucune correction aval).
- Les comptes A, S, E et v2.2 sont rendus séparément. Les anomalies A ne sont pas masquées par une réussite P.
- Aucune revendication de convergence, qualité scientifique ou utilité de classification ne découle de 40 updates ou de 60 sorties.

### Échec / arrêt

Arrêter sans augmenter automatiquement le budget si mémoire sous seuil, NaN/Inf, gradient manquant, dimensions/labels incohérents, port hors plage, violation d'une contrainte P garantie, token `-1` transformé, autre négatif fusionné avec le token, écriture vers un chemin historique ou consultation d'une partition interdite. Une sortie P correcte mais v2.2 invalide est rapportée telle quelle; l'écart ne justifie pas de modifier v2.2.

## 9. Limites scientifiques

- Les rapports actuels ne relient pas les anomalies à des lignes CIC brutes sans ambiguïté et ne fixent pas la version exacte de CICFlowMeter; la signification de `-1` reste inconnue.
- Les valeurs négatives très rares de Flow Duration, IAT, débit global et headers peuvent signaler des défauts source, sans permettre de les déclarer légitimes ou de les supprimer.
- Train_fit supporte l'analyse exploratoire et le fit, pas une preuve universelle du domaine physique.
- E5/port/STE/GP modifient la métrique d'apprentissage; une validité de contraintes ne garantit pas fidélité distributionnelle ou utilité downstream.
- A v5 est un smoke de 40 updates, 60 lignes et strictement 0 % valide v2.2; il sert de référence négative, non de preuve de convergence.
- Le test historique a été utilisé antérieurement dans le projet; aucune évaluation finale indépendante vierge ne peut être revendiquée sur cette base.

## Conclusion

**GO conditionnel pour coder un prototype A v6 isolé, avec les décisions ci-dessus; NO-GO pour tout entraînement/smoke immédiat.** La prochaine porte est la validation des données train_fit et la revue technique de la configuration, des sentinelles, de Destination Port et du gradient penalty. La séparation P/A/S/E et le validateur v2.2 doivent rester deux sorties indépendantes. Aucun code ou test n'a été créé/exécuté durant cette mission documentaire.





