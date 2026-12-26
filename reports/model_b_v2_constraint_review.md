# CyberVision Gen — Révision scientifique des contraintes pour B v2

## Périmètre et faits locaux

Cette revue est une proposition statique. Aucune contrainte, source, donnée, configuration active ou checkpoint n'a été modifié; aucun test, entraînement ou génération n'a été lancé. Le test.csv n'a pas été lu.

Les cinq égalités historiques sont vérifiées dans le train préparé sur 1 765 599 lignes. Pour Fwd Header Length, les huit en-têtes bruts contiennent un nom répété; après désambiguïsation pandas, le second devient .1. Les deux valeurs sont identiques sur les 2 830 743 lignes brutes scannées. Dans ces fichiers, Down/Up Ratio n'a aucune fraction (plage 0–156). Ce sont des constats sur les fichiers locaux, pas des résultats de modèle.

## Revue des cinq relations

| Relation | Formule ou définition CICFlowMeter | Observation train | Nature | Justification | Décision proposée | Risque scientifique |
|---|---|---|---|---|---|---|
| Fwd Header Length.1 = Fwd Header Length | Total des octets d'en-tête forward. Le code CICFlowMeter consulté signale une valeur d'en-tête dupliquée. | Valeurs identiques sur 2 830 743 lignes brutes; 0 violation sur 1 765 599 lignes préparées. Le même nom est présent deux fois dans les huit en-têtes bruts. | Redondance de schéma à traiter séparément | Doublon d'import/export, pas contrainte physique entre deux mesures indépendantes. | Retirer .1 du vecteur B v2; aucune pénalité d'égalité. Recalculer le scaler train-only après déduplication. | Si l'exporter changeait et que .1 représentait une nouvelle mesure, la déduplication perdrait de l'information; aucun indice de ce cas dans les fichiers inspectés. |
| Avg Fwd Segment Size = Fwd Packet Length Mean | Les deux proviennent des statistiques de tailles forward: somme/effectif et moyenne des mêmes statistiques de paquets. | Identiques dans le train préparé à la tolérance du validateur. | Redondance de schéma à traiter séparément | Même accumulateur, même effectif et même unité dans le code consulté. | Garder Fwd Packet Length Mean; exclure Avg Fwd Segment Size du vecteur v2. | Le mapping de nom peut différer dans un autre exporter; confirmer si la version change. |
| Subflow Fwd Packets = Total Fwd Packets | Subflow Fwd Packets = forward.size()/sfCount si sfCount>0, sinon 0. Le README décrit une moyenne par sous-flux. | Égalité observée sur le train préparé audité; elle n'est pas universelle par définition. | Relation empirique à surveiller uniquement | Une moyenne par sous-flux ne vaut généralement pas le total du flux; cela dépend de sfCount et des conditions du flux. | Supprimer de la loss dure et du validateur dur; conserver un monitor d'écart par classe. | Dépend du découpage des sous-flux et de la version du calculateur. |
| Subflow Bwd Packets = Total Backward Packets | Subflow Bwd Packets = backward.size()/sfCount si sfCount>0, sinon 0; moyenne par sous-flux dans la documentation. | Égalité observée sur le train préparé; sans preuve d'universalité. | Relation empirique à surveiller uniquement | Même distinction entre moyenne et total que côté forward. | Retirer de la loss dure; garder le monitor. | Dépend de sfCount, des règles de fin de flux et de la version exporter. |
| Avg Bwd Segment Size = Bwd Packet Length Mean | Les deux utilisent les mêmes statistiques bwdPktStats, divisées par l'effectif backward. | Identiques dans le train préparé à la tolérance du validateur. | Redondance de schéma à traiter séparément | Même statistique et même unité dans le code consulté. | Garder Bwd Packet Length Mean; exclure Avg Bwd Segment Size du vecteur v2. | Vérifier le mapping si le producteur de données change. |

Les cinq égalités historiques ne doivent pas rester comme cinq pénalités entre sorties libres: trois représentent des colonnes redondantes; les deux égalités Subflow confondent une moyenne par sous-flux avec un total.

## Définitions documentaires et contexte de version

- Les moyennes segment forward/backward proviennent des sommes statistiques divisées par les effectifs; les méthodes packet-length mean lisent les mêmes statistiques: [BasicFlow.java — calculs de taille](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2605-L2621) et [moyennes packet length](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L3638-L3663).
- Les compteurs Subflow divisent par sfCount, lié aux gaps temporels; le README les décrit comme moyennes: [BasicFlow.java — subflows](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2726-L2786), [CICFlowMeter ReadMe](https://github.com/jordan178169/CICFlowMeter/blob/master/ReadMe.txt#L499-L505).
- Le code source commente une longueur d'en-tête comme valeur dupliquée: [BasicFlow.java — dump](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L3310-L3318), [FlowFeature.java — index duplicatif](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/FlowFeature.java#L742-L750).
- Down/Up Ratio calcule backward.size()/forward.size() avant le cast double, donc division entière dans le code consulté: [BasicFlow.java — ratio](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2582-L2590). Les valeurs locales confirment l'intégralité; la version exacte de l'exporter qui a produit CIC-IDS2017 n'est pas établie.

## Types, unités et règles proposées

Le schéma v1 déclare 34 champs entiers. Le profil v2 retire l'alias entier Fwd Header Length.1 et deux aliases continus de moyennes, soit 61 caractéristiques: 33 entières, 28 continues et zéro booléen strict. SYN, PSH et URG sont des compteurs d'événements. Destination Port est entier et borné à [0,65535].

Down/Up Ratio est conservé comme entier pour cette filiation CICFlowMeter: expression Java entière et aucune fraction observée dans les huit fichiers. Revalider ce type si l'exporter change; ne pas le généraliser à d'autres outils.

Unités proposées: durées/IAT/Active/Idle en microsecondes selon les commentaires du code; port en numéro de port; débits en octets/s ou paquets/s; compteurs en événements/paquets; tailles en octets selon le champ d'export. La version de BasicFlow consultée utilise getPayloadBytes pour les statistiques forward/backward, donc consigner l'incertitude de couche si l'exporter change. Packet Length Variance est en octets carrés.

Contraintes dures proposées: valeurs finies; non-négativité sauf sentinelles; intégralité des 33 champs; bornes du port; sept triples min≤mean≤max autres que celui conditionné par la sentinelle; et limites des compteurs d'événements par nombre de paquets.

Flow IAT Min=-1 reste non résolu: masquer uniquement non-négativité sur cette cellule et le sous-terme Flow IAT Min≤Flow IAT Mean. Garder son test entier, Flow IAT Mean≤Flow IAT Max et les autres contraintes sur la ligne. Init Window=-1 garde ses masques documentés limités aux règles nonnegative/bounds de ces cellules. Pas de réparation ni suppression.

Les relations Subflow Bytes=Total restent des monitors, car la documentation les décrit également comme moyennes par sous-flux.

## Conclusion principale A–E

### A. Problèmes scientifiquement confirmés

- Les cinq égalités ne sont pas cinq lois générales: deux moyennes segment sont des champs redondants; Fwd Header Length.1 est un doublon de colonne; deux égalités Subflow confondent moyenne et total.
- Le doublon Fwd Header Length apparaît dans les huit en-têtes bruts et les deux colonnes sont identiques sur les lignes inspectées.
- Le code consulté définit les moyennes de segment depuis les mêmes statistiques et les compteurs Subflow comme des moyennes par sfCount.
- Down/Up Ratio est entier dans l'implémentation consultée par division entière; les valeurs locales concordent. Cette conclusion vaut pour cette provenance.

### B. Problèmes encore incertains

- Le commit CICFlowMeter exact qui a produit les fichiers téléchargés n'est pas identifié localement.
- La cause et la sémantique de Flow IAT Min=-1 restent non résolues; les 2 308 occurrences train sont conservées.
- Les types liés à l'exporter, notamment Down/Up et Subflow, doivent être revalidés si le générateur des données change.

### C. Corrections proposées

- Dédupliquer trois aliases du profil de 61 caractéristiques et refitter le scaler sur train uniquement.
- Supprimer Subflow=Total de la loss et des règles dures; rapporter les écarts par classe comme monitors.
- Remplacer la pénalité entière v1 par une formulation normalisée qui conserve la maille entière native et contrôle le gradient après inverse scaling.
- Journaliser séparément losses et normes de gradients; équilibrer par étude de sensibilité, sans auto-ajustement opaque au premier essai.

### D. Conditions obligatoires avant entraînement

Suivre la checklist de model_b_v2_test_plan.md: valider le profil 61D et son scaler train-only, réussir les fixtures contraintes/sentinelles/unités/gradients, vérifier les hashes A0/B, fixer un monitor train distinct et faire une nouvelle revue. Le test réel reste indépendant et non lu.

### E. Décision finale

**La conception de B v2 est suffisamment définie pour commencer une implémentation indépendante et versionnée.** Cela n'autorise pas l'entraînement, qui reste conditionné à l'implémentation et aux validations prescrites. Les fichiers de conception ci-joints ne sont pas exécutés.
