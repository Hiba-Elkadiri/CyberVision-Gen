# Diagnostic ciblé des signes et de Flow IAT — A v5

## Périmètre et sources

Audit descriptif en lecture seule des 60 lignes dans `results/experiments/hybrid_v5_a_diagnostic/a_v5_native_with_labels.csv`, du validateur v2.2, de `feature_support_exact_61d.csv` et `feature_support_by_class_61d.csv` (lignes train_fit uniquement). Aucun train_monitor/test, entraînement, génération ou modification de règle/modèle n'a été effectué. Le tableau `results/tables/v5_sign_violations_by_feature.csv` donne, pour chaque feature frappée par le validateur, comptes générés, extrêmes, références train_fit, sentinelles et excursions min/max.

## Constat général sur le signe

Les 529 violations `nonnegative` se répartissent sur 21 features. Les plus fortes sont Flow IAT Mean (60/60), Bwd Packets/s (60/60), Packet Length Variance (60/60) et Subflow Bwd Bytes (60/60). La majorité des features concernées n'a aucun négatif train_fit; leurs valeurs négatives générées sont donc incompatibles avec le support observé et leur sémantique habituelle. Pour quelques colonnes, des négatifs train_fit rares existent, mais les fréquences générées sont disproportionnées (ex. Bwd Header Length 53/60 contre 22/1 589 039; Fwd Header Length 26/60 contre 30/1 589 039; Flow Bytes/s 23/60 contre 45/1 589 039). Ces occurrences ne justifient pas un échantillonnage négatif fréquent.

Qualification prudente : longueurs, comptes, variances, durées et écarts de temps ont des définitions non négatives en arithmétique/physique ordinaire; la présence d'extrêmes négatifs minimes dans les exports CIC suggère des anomalies de calcul, signe ou overflow pour certaines features. Ainsi, la non-négativité est fortement défendable pour les compteurs de paquets/octets, ports et variance; pour les features calculées par CICFlowMeter et affectées de négatifs bruts rares, il faut distinguer définition sémantique et qualité réelle de la source. Le validateur reste inchangé.

## Flow IAT : origine des inversions observées

| Feature | A v5 min / médiane / max | Négatifs v5 | Train_fit min / max | Sentinelle -1 train_fit |
|---|---:|---:|---:|---:|
| Flow IAT Min | -1,251 / 0,948 / 2,527 | 8/60 | -14 / 120 000 000 | 2 079 |
| Flow IAT Mean | -43 598,317 / -20 962,606 / -7 101,118 | 60/60 | -12 / 120 000 000 | 61 |
| Flow IAT Max | 64 693,940 / 104 438,166 / 162 281,924 | 0/60 | -12 / 120 000 000 | 0 |

Les 60 lignes violent le côté inférieur `Flow IAT Min <= Flow IAT Mean`; aucune ne viole `Flow IAT Mean <= Flow IAT Max`. Les minima ne sont jamais exactement -1 dans les sorties. Les huit minima négatifs générés ne sont donc pas la sentinelle documentée comme non résolue. La cause immédiate des inversions est la moyenne négative sur les 60 lignes. Le modèle v5 exclut Flow IAT d'E5 et produit ses trois valeurs via des sorties libres indépendantes; ce n'est pas une erreur du décodeur E5. Les observations négatives train_fit de Flow IAT Mean (64) ne prouvent ni une sémantique négative légitime ni que la règle doit être retirée; les causes (durée négative, overflow, calcul) restent à déterminer. Une représentation conjointe est indiquée, mais doit inclure un état/traitement explicite de l'anomalie/sentinelle au lieu d'imposer aveuglément l'ordre sur les cas douteux.

## Qualification des cas prioritaires

| Feature(s) | Éléments constatés | Statut conseillé pour l'analyse (sans modifier le validateur) |
|---|---|---|
| Flow IAT Min | 8 négatifs v5, aucun exactement -1; 2 079 sentinelles -1 train_fit dans l'audit. | Sentinelle -1 non résolue; négatifs hors sentinelle à investiguer. Ne pas déclarer la règle satisfaite. |
| Flow IAT Mean / Max | Mean négatif 60/60; Max positif 60/60; mean négative rare (64 train_fit). | Définition attendue non négative, mais données brutes anormales; règle/observations contradictoires à résoudre. |
| Bwd Packets/s | Négatif 60/60, aucun négatif train_fit. | Non-négativité sémantiquement très forte; échec v5 hors support observé. |
| Packet Length Variance | Négatif 60/60, aucun négatif train_fit. | Variance non négative par définition mathématique; contrainte dure justifiée. |
| Subflow Bwd Bytes | Négatif 60/60, aucun négatif train_fit. | Compteur d'octets non négatif; contrainte sémantique forte. |
| Bwd/Fwd Header Length | 53/60 et 26/60 négatifs; rares négatifs train_fit et extrêmes massifs. | Sémantique de longueur positive; exceptions train_fit probablement anomalie, origine à vérifier. Ne pas apprendre une fréquence négative de 88 %/43 %. |
| Flow Bytes/s | 23/60 négatifs, 45 train_fit négatifs sur 1,59 M. | Débit devrait être non négatif; cas bruts rares liés possiblement au calcul/durée. Contradictoire au niveau observationnel, investigate source avant politique de données. |
| Fwd IAT Total | 21/60 négatifs, zéro négatif train_fit. | Total d'intervalles non négatif par sens; violation v5 clairement hors support. |
| Total Length of Bwd Packets | 15/60 négatifs, zéro train_fit négatif. | Longueur totale d'octets non négative; contrainte sémantique forte. |
| Destination Port | 1/60 valeur -16; train_fit entre quasi-0 et 65534; une borne 0–65535 violée. | Port borné est une contrainte sémantique certaine; anomalie générée, hors support. |

Le tableau CSV contient aussi Bwd IAT Std/Total, Fwd IAT Mean/Min, Fwd Packets/s, sous-flux, comptes et autres features avec violations. Les `-1` synthétiques de Fwd IAT Min, act_data_pkt_fwd et compteurs ne disposent pas d'une sémantique de sentinelle confirmée par la règle applicable; leur valeur est à traiter comme sortie hors support, pas comme sentinelle présumée.

## Catégories de règles

- **Physique/mathématique certaine ou quasi certaine :** variance, port dans [0,65535], nombres de paquets/octets et flags binaires. Non-négativité de ces grandeurs doit rester une exigence de génération; leurs négatifs synthétiques ne sont pas défendables.
- **Sémantique probable, définition de calcul/export à confirmer :** durées, IAT, tailles d'en-tête et taux. La définition attendue est non négative; les rares négatifs train_fit peuvent résulter d'anomalies amont et n'en font pas une modalité légitime.
- **Empirique :** égalités Subflow/Total ne doivent pas être requalifiées en contraintes physiques sur ce diagnostic.
- **Sentinelle non résolue :** Flow IAT Min=-1 demeure une exception spécifique du validateur. Le générateur n'a émis aucun -1 exact ici. Ne pas extrapoler cette exception aux autres variables.

## Pistes techniques

**A. Architecture :** paramétrisations non négatives pour les grandeurs mathématiquement non négatives, têtes explicites pour ports entiers bornés, et diagnostic/masque train-only séparé pour valeurs amont suspectes. Les négatifs train_fit rares ne doivent pas être synthétisés à leur fréquence brute avant d'avoir résolu la provenance. Une représentation jointe Flow IAT peut créer Min/Mean/Max cohérents pour les observations ordinaires, tout en isolant les cas sentinelles/anormaux dans un état documenté.

**B. Variables ambigües :** pour Flow IAT Min, séparer une modalité candidate -1 (sans lui donner une interprétation) des autres valeurs et ne pas forcer E5 sur les cas concernés tant que l'ordre des vraies valeurs n'est pas clarifié. Ne pas inventer de sentinelle pour les headers/rates.

**C. Investigation nécessaire :** remonter les négatifs rares à la provenance CICFlowMeter/ETL, examiner les calculs des taux lors de durées négatives/zéro, vérifier l'overflow des longueurs d'en-tête et décider sur preuve si certaines lignes train_fit sont corrompues. Aucune donnée n'est supprimée ou corrigée ici.

## Décision

**GO conditionnel après investigation de provenance et formalisation de la politique des observations anomalies/sentinelles.** Les données actuelles justifient techniquement de contraindre les négatifs synthétiques pour les quantités mathématiquement non négatives, mais elles ne justifient ni de traiter tous les négatifs train_fit comme légitimes, ni de déclarer résolue la sentinelle Flow IAT. Une nouvelle architecture peut être prototypée en isolant explicitement ces cas; l'entraînement n'est pas autorisé par ce rapport.

