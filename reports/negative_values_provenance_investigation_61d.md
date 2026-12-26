# Investigation de la provenance des valeurs négatives — 61D

**Date : 19 décembre 2026 — investigation train-only et revue de provenance**

## Conclusions principales

1. Les valeurs négatives atypiques ne sont pas apparues pendant la construction de `train_fit`/`train_monitor`. Elles sont déjà présentes dans `data/processed/train.csv`, le précédent intermédiaire d’entraînement, et leurs comptes/minima concordent avec la réunion de `train_fit` et `train_monitor` après inversion des deux scalers.
2. Le code local ETL ne clippe ni ne remplace les valeurs négatives finies : il convertit le numérique, transforme les ±Inf en valeurs manquantes puis impute les manquants par une moyenne train-only, avant `StandardScaler`. Il peut donc remplacer des infinis, pas expliquer les négatifs finis de grande amplitude observés.
3. Les 70 lignes train ayant une durée négative ont aussi toutes un `Flow Packets/s` négatif; 47 ont un `Flow Bytes/s` négatif. Le calcul direct CICFlowMeter du débit par seconde divise les octets/paquets par la durée sans garde pour une durée négative. La relation explique les taux négatifs et leurs valeurs à très faible erreur numérique. La cause antérieure de la durée négative elle-même reste à établir.
4. Aucun des trois motifs `Flow IAT Min = -1`, `Init_Win_bytes_* = -1` et `min_seg_size_forward = -1` ne peut être qualifié de sentinelle sémantiquement confirmée à partir des preuves primaires identifiées. Les `Init_Win_bytes_* = -1` sont très fréquents et traités comme sentinelles par le schéma local, mais l’implémentation CICFlowMeter examinée n’inscrit pas explicitement cette convention et un ticket amont pose la question sans réponse documentée.
5. Les huit CSV bruts CIC-IDS2017 sont présents localement, mais les identifiants de provenance source/ligne ont été retirés du `train.csv` final et les fichiers de travail ETL sont supprimés. Sans reconstruire le dédoublonnage et la partition à partir des sources brutes, il n’est pas possible d’affirmer, ligne par ligne, quel CSV brut contient chaque anomalie. Cette reconstruction n’a pas été lancée, afin de préserver le périmètre train-only et de ne pas lire indirectement la portion test.

## Périmètre et preuves locales examinées

- Les huit fichiers CIC-IDS2017 sont présents sous `data/raw/` (les fichiers sources listés dans le rapport de préparation totalisent 2 830 743 lignes brutes). Ils n’ont pas été ouverts ligne par ligne dans cette mission, et aucun téléchargement/remplacement n’a été effectué.
- L’intermédiaire train-only `data/processed/train.csv` contient 1 765 599 lignes; il a été lu pour cette analyse. `test.csv` n’a pas été consulté.
- Le script de préparation et ses métadonnées examinés : [prepare_dataset.py](../src/data/prepare_dataset.py), [rapport de préparation](../data/splits/preparation_report.json), [paramètres de normalisation/initiaux](../data/splits/preprocessing_parameters.json), [préparation B v2](../src/data/prepare_model_b_v2_data.py) et [paramètres B v2](../data/splits/model_b_v2_preprocessing_parameters.json).
- La préparation B v2 reconstitue les unités natives par `z_ancien × scale_ancien + mean_ancien`, sélectionne les 61 colonnes et ajuste son nouveau scaler uniquement sur `train_fit`. Elle n’a pas de règle de réparation des valeurs négatives.
- Les comptes de `train.csv` après inversion du scaler initial concordent avec ceux calculés sur l’union de `train_fit` et `train_monitor` après inversion du scaler B v2. Cette comparaison établit l’antériorité à B v2, pas l’origine exacte avant le premier `train.csv`.
- Le `preparation_report.json` donne les comptes de manquants/Inf sur les fichiers sources *avant dédoublonnage et partition*; ces totaux globaux décrivent le comportement ETL mais ne sont pas présentés comme des comptes train-only.

## Tableau feature / valeurs / origine / preuve / confiance

| Feature | Valeurs observées dans l’intermédiaire train | Origine démontrée / preuve disponible | Niveau de confiance |
|---|---|---|---|
| Flow Duration | 70 négatifs : -1 (67), -4 (1), -12 (2); tous BENIGN. | Valeurs déjà présentes dans `train.csv`; durée CICFlowMeter = dernier timestamp − premier timestamp, sans garde de signe dans le code examiné. Un ordre temporel inversé dans le flux est une cause plausible, non attribuable à ces lignes sans identifiant brut. | Élevé : préexistence avant B v2; moyen : mécanisme timestamps; faible : événement source précis. |
| Flow IAT Min | 2 423 négatifs : -1 (2 308), 115 autres de -2 à -14. Hors -1 : BENIGN 105, DoS Hulk 9, DDoS 1. | Les valeurs sont préexistantes dans `train.csv`. CICFlowMeter ajoute des deltas `timestamp_courant − timestamp_précédent` à la statistique IAT. Le code examiné exporte directement le minimum de la statistique sans branche explicite `-1`. Aucun texte amont consulté ne définit `-1` comme sentinelle de cette feature. | Élevé : préexistence; moyen : IAT négatifs possibles par ordre temporel; faible : sens de `-1`. |
| Flow IAT Mean | 70 négatifs : -1 (67), -4 (1), -12 (2); BENIGN. | Même groupe que les durées négatives; résultat de la statistique des deltas IAT. Pas de transformation négative dans l’ETL. | Élevé : préexistence et association; moyen : calcul de deltas; faible : cause au niveau capture. |
| Flow IAT Max | 70 négatifs : -1 (67), -4 (1), -12 (2); BENIGN. | Même groupe que Flow Duration/Mean; la colonne est écrite directement depuis `flowIAT.getMax()` dans l’implémentation examinée. Cela ne confirme pas que la version CICFlowMeter du dataset était identique. | Élevé : préexistence; moyen : calcul; faible : version et événement d’origine. |
| Flow Packets/s | 70 négatifs : -2 000 000 (67), -500 000 (1), -166 666,67 (2); BENIGN. | Exactement 70 lignes avec durée négative ont un débit paquets négatif. Le calcul CICFlowMeter est `packetCount / (duration/1 000 000)` sans garde de durée négative; recalcul depuis compteurs et durées reproduit les valeurs à une erreur absolue maximale d’environ 3,4×10⁻⁵. | Élevé : relation arithmétique observée et code de référence; moyen : version utilisée pour CIC-IDS2017. |
| Flow Bytes/s | 47 négatifs, tous sur les 70 lignes à durée négative; valeurs principales -12 000 000 (33), -8 000 000 (10), et quatre autres occurrences (-193 M, -666 666,67, -1 M, -261 M). | CICFlowMeter divise `(forwardBytes + backwardBytes)` par `duration/1 000 000` sans garde de signe. Le recalcul à partir des longueurs et durée reproduit le débit avec une erreur absolue max d’environ 2,6×10⁻⁴, faible à cette échelle. | Élevé : relation arithmétique observée et code de référence; moyen : version précise du générateur. |
| Fwd Header Length | 30 négatifs; minimum -32 212 234 632; tous BENIGN. | Dans le code examiné, les longueurs d’en-tête paquet sont additionnées sans contrôle de non-négativité. L’accumulateur de flux est de type `long`; les valeurs sont déjà présentes avant B v2. Les amplitudes proches de multiples de puissances de deux évoquent une valeur d’entrée ou un problème d’entier signé, mais ne le prouvent pas. | Élevé : préexistence; faible : overflow/parser; faible : source exacte. |
| Bwd Header Length | 22 négatifs; minimum -1 073 741 320; tous BENIGN. | Même chemin d’accumulation de `packet.getHeaderBytes()` que Fwd Header Length; pas de garde locale visible dans la version consultée. Impossible de confirmer que `getHeaderBytes()` était déjà négatif sans remonter à la capture/parser exact. | Élevé : préexistence; faible : overflow/parser. |
| min_seg_size_forward | 30 négatifs : -83 885 313 (21), -536 870 660 (6), -536 870 661 (2), -1 (1); tous BENIGN. | Le code courant initialise cette valeur au premier `headerBytes`, puis applique `Math.min` sans contrôle de signe. Cela peut propager une longueur d’en-tête invalide; la production de cette valeur par le parser n’est pas vérifiée. `-1` n’est pas confirmé comme sentinelle. | Élevé : préexistence et propagation possible; faible : origine du nombre négatif. |
| Fwd IAT Min | 12 négatifs : -1 (10), -8 (1), -12 (1); DoS Hulk 8, DDoS 2, DoS GoldenEye 2. | Le code examiné calcule `currentTimestamp − forwardLastSeen` et renvoie le minimum si plusieurs paquets forward existent. Un delta négatif peut venir d’un ordre de timestamps décroissant; aucun mapping explicite vers -1 n’est montré. | Élevé : préexistence; moyen : mécanisme de delta; faible : événements précis. |
| Init_Win_bytes_forward | -1 : 565 765 (BENIGN 565 764, PortScan 1); sinon plage observée non négative. | Valeur empirique antérieure à B v2. Le `BasicFlow` de référence initialise le champ à 0 et lui assigne la fenêtre retournée par le paquet; le `BasicPacketInfo` consulté initialise son champ TCP window à 0 et expose un setter direct. Le code ne qualifie pas -1 de sentinel. Un ticket CICFlowMeter de 2019 pose précisément la question pour CIC-IDS2017, sans réponse explicative visible. | Élevé : fréquence/préexistence; faible : sens de -1. |
| Init_Win_bytes_backward | -1 : 808 315; présent dans plusieurs classes, notamment BENIGN 693 900 et DDoS 27 835 dans fit. | Même chaîne d’affectation via valeur TCP window; aucune signification officielle de -1 n’a été confirmée dans les éléments consultés. L’observation répétée et l’usage historique local comme sentinelle constituent une convention empirique, pas une preuve sémantique. | Élevé : fréquence/préexistence; faible : sens de -1. |

Les valeurs de `Init_Win_bytes_*` sont souvent résumées comme la fréquence de `-1`; le décompte train global est respectivement 565 765 et 808 315. Dans le schéma local, ces valeurs sont admises comme sentinelles, mais cela ne les transforme pas en conventions officiellement documentées.

## Audit ETL, conversions et non-finis

### Ce que fait effectivement le pipeline local

Le code ETL lit les CSV avec pandas, retire les espaces des noms de colonnes, dédoublonne les lignes exactes, partitionne par fichier source × label, convertit les features avec `pd.to_numeric(errors="coerce")`, remplace ±Inf par NaN, impute chaque feature avec une moyenne calculée sur le train, puis applique `StandardScaler` ajusté sur le train. Aucun `clip`, `abs`, remplacement des négatifs, cast vers entier ou règle de sentinelle n’apparaît dans ces opérations.

Le rapport de préparation recense, avant dédoublonnage/partition, 1 358 NaN et 1 509 Inf pour `Flow Bytes/s`, et 2 867 Inf pour `Flow Packets/s` (0 NaN pour cette dernière). Les autres features prioritaires ne présentent pas de manquants/Inf dans ce résumé. Les valeurs non finies sont remplacées/imputées, puis aucun NaN/Inf n’est observé après inversion sur le `train.csv` analysé. Les moyennes imputées train-only enregistrées sont environ 1 636 349,65 pour `Flow Bytes/s` et 51 605,96 pour `Flow Packets/s` : elles ne produisent pas les valeurs négatives finies du tableau.

Le calcul CICFlowMeter examiné divise directement les octets ou paquets par `Flow Duration/1e6`; les méthodes directional-packets/s vérifient quant à elles `duration > 0` et renvoient zéro sinon. Cette différence de garde explique pourquoi les taux globaux sont vulnérables à une durée non positive tandis que les taux directionnels ont une branche de protection dans cette version. Les divisions par zéro peuvent produire Inf/NaN avant ETL, cas que la préparation gère par imputation; les valeurs négatives finies observées s’expliquent mieux par une durée négative que par une division par zéro.

### Comparaison entre intermédiaires

Les valeurs natives reconstruites depuis `train.csv` et depuis `train_fit + train_monitor` ont les mêmes comptes négatifs et les mêmes minima pour les 12 features prioritaires. Exemples concordants : 70 `Flow Duration < 0`, 2 423 `Flow IAT Min < 0` dont 2 308 à -1, 70 `Flow IAT Mean/Max < 0`, 70 débits paquets négatifs, 47 débits octets négatifs, 30/22 longueurs d’en-tête négatives, 30 `min_seg_size_forward` négatifs et 12 `Fwd IAT Min` négatifs. Cela exclut le nouveau scaler B v2 comme source des anomalies.

La comparaison est basée sur valeurs/inventaires agrégés, pas sur une correspondance row ID complète vers le CSV source brut. Les champs `__source_file`, `__source_row` et `__group_order` servent temporairement au split, puis sont retirés des CSV finaux; les fichiers de travail sont supprimés par `prepare_dataset.py`. Par conséquent, l’origine « présente dans le jeu CIC brut exact » est fortement probable mais pas démontrée ligne à ligne pour les anomalies de train.

## Sentinelles : statut documentaire

| Motif | Fait observable | Statut sémantique |
|---|---|---|
| Flow IAT Min = -1 | 2 308 occurrences train; données intactes à travers l’ETL et B v2. | **Non confirmé.** La source Java consultée écrit le minimum IAT calculé et n’a pas de conversion explicite en -1. La version de l’exporteur CIC-IDS2017 n’est pas identifiée. L’exemption du validateur est uniquement une décision locale provisoire. |
| Init_Win_bytes_forward/backward = -1 | 565 765 / 808 315 occurrences train; le schéma local les autorise. | **Marqueur empirique, sens non confirmé.** Le code consulté passe la valeur de fenêtre TCP du paquet mais ne décrit pas -1 comme sentinel. Le ticket [CICFlowMeter #21](https://github.com/ahlashkari/CICFlowMeter/issues/21) documente la question sur ces valeurs, non leur signification. |
| Flow Duration/Mean/Max = -1 | 67 occurrences de chacune; les valeurs se trouvent dans un motif plus large de durée négative, parfois -4/-12. | **Sentinelle non confirmée.** Le motif est compatible avec des timestamps ou deltas non monotones; ne pas assimiler automatiquement -1 à une valeur manquante. |
| min_seg_size_forward = -1 | Une occurrence observée parmi 30 négatifs. | **Sentinelle non confirmée.** Aucune convention locale ou source primaire ne l’établit. |

**Aucune sentinelle parmi les priorités n’est confirmée par une définition officielle reliée à la version CICFlowMeter ayant produit ces CSV.** La séparation des `-1` demeure utile analytiquement, mais son nom doit rester « valeur sentinelle candidate » tant que l’exporteur exact ou une documentation de dataset ne confirme pas la sémantique.

## Causes confirmées et hypothèses

### Confirmé par les artefacts locaux

- Les valeurs négatives sont déjà dans l’intermédiaire train `train.csv`, avant la préparation B v2; `train_fit`/`train_monitor` n’en sont pas la source.
- L’ETL ne transforme pas les nombres négatifs finis selon son code. Son nettoyage vise les NaN/non-numériques/±Inf.
- Les 70 durées négatives covarient avec les 70 débits paquets négatifs; les 47 débits octets négatifs sont inclus dans ce groupe. Les formules de débit CICFlowMeter et les comptes/longueurs train reproduisent pratiquement les taux observés.
- Les sentinelles candidates `Init_Win_*=-1` et `Flow IAT Min=-1` ne sont pas créées par le scaler B v2.

### Hypothèses non établies

- **Timestamps hors ordre ou retour temporel** : plausible pour les durées/IAT négatifs puisque le code de référence soustrait le timestamp précédent/début sans corriger le signe. Les captures originales et la version d’exporteur n’ont pas été reliées à ces lignes.
- **Débordement ou parsing signé d’en-têtes** : les amplitudes très grandes, souvent proches de multiples de puissances de deux, suggèrent une anomalie d’entier ou de valeur `headerBytes` en amont. L’accumulateur Java observé est un `long`; cela ne suffit pas à prouver un overflow dans cette implémentation ni à identifier le champ source erroné.
- **Fenêtre TCP indisponible représentée par -1** : plausible, mais incompatible avec l’absence de convention explicite dans la classe consultée; le setter peut transmettre une valeur venant d’un parseur différent. Il faut le commit/version exact et son comportement.
- **`Flow IAT Min=-1` pour absence de deltas** : non étayé par le code consulté, qui demande directement le minimum de la statistique. Une valeur `-1` peut venir d’une autre version, d’un exporteur modifié ou d’une anomalie de donnée; le statut reste ouvert.

## Documentation technique examinée

- CIC indique que les CSV de CIC-IDS2017 ont été produits par CICFlowMeter : [page officielle CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html).
- La branche publique actuellement consultable de [`BasicFlow.java`](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2611-L2647) expose les calculs de rates/Down-Up; les mises à jour de timestamp/IAT et les champs d’en-tête se trouvent dans le même fichier ([mise à jour des IAT](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2530-L2607), [export des statistiques](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L3283-L3305)).
- La classe publique [`BasicPacketInfo.java`](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicPacketInfo.java) initialise TCPWindow à zéro et expose getter/setter; ce code n’est pas une preuve que la même version a été utilisée pour le dataset.
- Un utilisateur a signalé les `Init_win_bytes_forward = -1` de CIC-IDS2017 et demandé leur sens en 2019; la page du ticket ne fournit pas d’explication faisant autorité : [issue #21](https://github.com/ahlashkari/CICFlowMeter/issues/21).
- La version/commit CICFlowMeter ayant construit les CSV locaux n’est pas enregistrée dans les artefacts de projet. La comparaison au `master` public est donc un examen de mécanisme possible, pas une preuve de version.

## Proposition de traitement, sans application

| Anomalie | Traitement scientifique proposé |
|---|---|
| Flow Duration / Flow IAT Mean/Max négatifs | Garder les lignes intactes; demander ou reconstruire, dans une nouvelle étude explicitement autorisée, le lien train-only vers fichier/source-row et les timestamps. En attendant, ne pas les normaliser en sentinelle ni les supprimer. |
| Flow Packets/s et Flow Bytes/s négatifs | Les interpréter séparément des débits non finis. Documenter qu’ils découlent arithmétiquement de durées négatives; garder une classe d’anomalie de qualité distincte si une représentation future est approuvée. Ne pas les « corriger » par valeur absolue ou clipping. |
| Inf/NaN des taux | Le comportement ETL existant les impute par moyenne train-only. Pour les futures variantes, comparer explicitement indicateur de non-fini + valeur imputée contre politique actuelle, seulement après validation et avec provenance; ce rapport n’applique aucune modification. |
| Flow IAT Min négatif hors -1 | Ne pas regrouper -2…-14 avec -1. Conserver `-1` comme valeur candidate identifiée, sans lui attribuer de sémantique avant confirmation; isoler les autres négatifs dans un audit de provenance temporelle. |
| Fwd IAT Min négatif | Traiter comme IAT négatif potentiel par ordre temporel; aucun sentinel n’est défini. Garder les valeurs et rechercher le flux source avant décision. |
| Fwd/Bwd Header Length négatifs | Ne pas imposer la non-négativité dans une représentation prétendue fidèle avant d’avoir vérifié le champ `headerBytes` amont et le commit de l’exporteur. Ne pas élargir silencieusement les contraintes du GAN. |
| min_seg_size_forward négatif, dont -1 | Maintenir les valeurs séparées et signaler les extrêmes; ne pas considérer -1 comme sentinel. Vérifier parsing et valeur header par paquet si les traces/provenance sont disponibles. |
| Init_Win_bytes_* = -1 | Nommer explicitement ces valeurs sentinelles candidates dans les rapports; garder leur masse séparée, mais ne pas leur donner une interprétation « fenêtre absente/non TCP » sans preuve de l’exporteur exact. |

### Prochaine preuve nécessaire

Pour confirmer la provenance brute, il faudrait produire une version d’audit qui conserve l’identifiant `(nom fichier CIC, numéro de ligne brute, occurrence unique après dédoublonnage)` **avant** retrait des colonnes internes, puis comparer uniquement les observations assignées à l’entraînement par la règle de split existante. Il faudrait également identifier le commit/configuration CICFlowMeter utilisé, et récupérer la logique de parsing `headerBytes`/TCPWindow correspondante. Ce travail requiert une étape dédiée; il n’a pas été exécuté ici.

## État des modifications

Seul ce rapport a été créé. Aucune donnée, contrainte, script, modèle ou checkpoint n’a été modifié; aucun entraînement, aucune génération et aucune lecture de `test.csv` n’ont eu lieu. **J’attends une autorisation distincte avant de reconstruire la provenance ligne à ligne, de changer la politique de sentinelles ou d’appliquer un traitement aux valeurs.**
