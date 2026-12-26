# Provenance ligne à ligne des anomalies CIC-IDS2017 — 61D

**Date : 19 décembre 2026 — lecture seule — résultat : correspondance brute non récupérable sous la frontière train-only actuelle**

## Résumé exécutif

Les trois rapports antérieurs ont été lus intégralement : [investigation de provenance](negative_values_provenance_investigation_61d.md), [audit exact des supports](feature_support_exact_audit_61d.md) et [investigation de représentation/qualité](representation_and_data_quality_investigation_61d.md).

Les huit CSV bruts locaux sont présents et leurs en-têtes ont été inspectés. **Aucune ligne de données brute n’a été lue dans cette mission** : les fichiers contiennent la suite complète des observations CIC-IDS2017, tandis qu’aucun index train-only reliant les observations à leurs fichiers/lignes sources n’a été conservé. Or le split historique dépend d’un dédoublonnage global et de tailles de groupes comptées avant la coupure. Rejouer ces opérations directement sur les CSV bruts obligerait à traiter des lignes hors train, ce que la consigne interdit.

Résultat ligne par ligne : **0 correspondance brute nom de fichier + numéro de ligne confirmée; 0 tentative de recherche sur les lignes brutes**. Cela signifie « non établi sous le périmètre autorisé », et non « aucune anomalie n’existe dans les sources ». Les valeurs et classes restent établies dans l’intermédiaire train-only `train.csv` et dans `train_fit`/`train_monitor`. Les comptes concordent entre ces intermédiaires, mais ce rapprochement ne restaure pas les identifiants bruts.

`test.csv` n’a pas été ouvert ni lu. Aucun entraînement, génération, nettoyage ou modification n’a été effectué. Aucun CSV de correspondance n’est créé, puisqu’il ne contiendrait pas de correspondances directes vérifiées.

## Méthodologie et périmètre

- Lecture intégrale des trois rapports listés ci-dessus, du code initial de préparation, du rapport et des paramètres de prétraitement, et du script de préparation B v2.
- Comptes et valeurs train-only repris des audits déjà calculés sur `train.csv`, `train_fit` et `train_monitor`; aucune observation test n’a été utilisée.
- Examen des huit CSV de `data/raw/` limité à l’inventaire et à la première ligne d’en-tête : chaque source a 79 colonnes contenant les champs CICFlowMeter et `Label`. Les en-têtes ne contiennent ni `Timestamp`, ni `Source IP`, ni `Destination IP`; les CSV disponibles ne permettent donc pas de tester directement la monotonie temporelle ni de reconstituer des identifiants réseau. Aucun PCAP ni autre source paquet n’a été utilisé. Aucune donnée de ligne brute n’a été affichée ou analysée.
- Aucun recalcul du dédoublonnage à partir des CSV bruts, aucune jointure brute/train, et aucun scan de valeurs négatives dans les sources n’ont été entrepris.

### Pourquoi la correspondance exacte ne peut pas être reconstruite ici

Le code [prepare_dataset.py](../src/data/prepare_dataset.py) suit ces étapes :

1. Il parcourt les CSV dans l’ordre de nom de fichier, nettoie les espaces du nom de colonne et du label, puis calcule un hash pandas 64 bits de **la ligne entière** (`hash_pandas_object(..., index=False)`). Une table SQLite `seen` retient la première occurrence d’un hash. Le code appelle cela une déduplication exacte; techniquement, l’identité est fondée sur un hash 64 bits et comporte donc le risque théorique d’une collision.
2. Pour chaque ligne conservée, il stocke temporairement `__source_file`, `__source_row` (index de ligne de données source, commençant à zéro) et `__group_order` (rang des lignes uniques dans le groupe fichier source × label).
3. Après cette déduplication globale, il calcule, pour chaque groupe source × label, `cut = int(n_unique × 0.70)`. Les rangs `__group_order < cut` entrent dans train; les rangs restants entrent dans test. Les labels sous le seuil d’exclusion sont retirés.
4. Les champs de provenance internes sont supprimés des colonnes de sortie. `train.csv` ne contient que les variables sélectionnées et `Label`. Dans le bloc `finally`, les fichiers de travail `.deduplicated_work.csv`, `.dedup_hashes.sqlite3`, `.train_unscaled.csv` et `.test_unscaled.csv` sont supprimés.
5. Le pipeline transforme les colonnes numériques par coercition numérique, convertit ±Inf en valeurs manquantes, impute avec des moyennes calculées sur train, puis classe les variables candidates par information mutuelle sur les premières observations train disponibles (jusqu’à 3 000 par classe, `random_state=42`, `n_neighbors=3`) et retient au plus 64 variables. Il ajuste ensuite `StandardScaler` progressivement sur train et le réutilise pour les deux partitions.

Pour identifier un rang unique fidèle, il faut donc connaître l’état de déduplication globale antérieur et le nombre d’uniques de chaque groupe source × label. Recalculer ces éléments depuis les huit CSV bruts demanderait de parcourir aussi des observations du segment hors train; les omettre changerait potentiellement les hashes retenus, les rangs uniques et les coupures. Utiliser les agrégats de groupe issus de ce parcours pour ensuite sélectionner des lignes brutes exploiterait indirectement des informations calculées sur ces observations. Sans un manifeste train-only créé à l’époque ou les colonnes d’identifiant conservées, il n’existe pas de chemin de reconstruction satisfaisant simultanément la fidélité historique et l’interdiction de consulter/reconstruire le segment test.

## Comptes train et état des correspondances

Les comptes ci-dessous portent sur l’union des 1 589 039 lignes `train_fit` et des 176 560 lignes `train_monitor`, soit 1 765 599 observations du train préparé. Les comptes par feature se chevauchent et ne sont pas des nombres de lignes distinctes. La colonne `-1` signale la valeur observée; elle ne lui confère pas la sémantique de sentinelle.

| Feature | Occurrences négatives train | Valeurs remarquables et classes | Correspondance brute fichier/ligne |
|---|---:|---|---|
| Flow Duration | 70 | BENIGN 70 : -1 (67), -4 (1), -12 (2). | Non établie; aucune ligne brute lue. |
| Flow IAT Min | 2 423 | BENIGN 2 282, DoS Hulk 124, DDoS 10, DoS GoldenEye 3, FTP-Patator 2, SSH-Patator 2. `-1` : 2 308 (candidat non confirmé); 115 autres valeurs de -2 à -14. | Non établie; aucune ligne brute lue. |
| Flow IAT Mean | 70 | BENIGN 70 : -1 (67), -4 (1), -12 (2). | Non établie; aucune ligne brute lue. |
| Flow IAT Max | 70 | BENIGN 70 : -1 (67), -4 (1), -12 (2). | Non établie; aucune ligne brute lue. |
| Flow Packets/s | 70 | BENIGN 70 : -2 000 000 (67), -500 000 (1), -166 666,67 (2). Toutes les 70 durées négatives ont ce taux négatif. | Non établie; aucune ligne brute lue. |
| Flow Bytes/s | 47 | BENIGN 47 : -12 000 000 (33), -8 000 000 (10), quatre autres valeurs négatives. Ces 47 lignes sont dans le groupe des 70 durées négatives. | Non établie; aucune ligne brute lue. |
| Fwd Header Length | 30 | BENIGN 30; minimum -32 212 234 632. | Non établie; aucune ligne brute lue. |
| Bwd Header Length | 22 | BENIGN 22; minimum -1 073 741 320. | Non établie; aucune ligne brute lue. |
| min_seg_size_forward | 30 | BENIGN 30 : -83 885 313 (21), -536 870 660 (6), -536 870 661 (2), -1 (1). | Non établie; aucune ligne brute lue. |
| Fwd IAT Min | 12 | DoS Hulk 8, DDoS 2, DoS GoldenEye 2 : -1 (10), -8 (1), -12 (1). Aucun sentinel confirmé. | Non établie; aucune ligne brute lue. |
| Init_Win_bytes_forward | 565 765 | `-1` : BENIGN 565 764, PortScan 1. Valeur candidate de sentinelle, sens non confirmé. | Non établie; aucune ligne brute lue. |
| Init_Win_bytes_backward | 808 315 | `-1` dans BENIGN 770 659, DDoS 30 997, DoS GoldenEye 2 111, DoS Hulk 1 341, DoS Slowhttptest 1 941, DoS slowloris 1 187, FTP-Patator 36, PortScan 21, SSH-Patator 10 et Web Attack XSS 12. Sens non confirmé. | Non établie; aucune ligne brute lue. |

Le validateur précédent signalait 205 lignes invalides dans `train_fit` et 17 dans `train_monitor` (222 lignes train distinctes au total) dues aux règles dures, principalement de non-négativité. Ce nombre ne représente pas tous les champs négatifs : il exclut des marqueurs -1 actuellement exemptés/acceptés et ne doit pas être additionné aux occurrences du tableau.

### Cas de cooccurrence établis au niveau train

Dans les valeurs natives reconstruites de `train.csv`, les 70 lignes avec `Flow Duration < 0` ont également toutes `Flow Packets/s < 0`; 47 d’entre elles ont `Flow Bytes/s < 0`. Le calcul direct des débits depuis les compteurs, les longueurs d’octets et la durée reproduit les taux observés à faible erreur numérique. Cela confirme une relation arithmétique dans l’intermédiaire train, mais ne prouve pas le timestamp ni le paquet source à l’origine de la durée négative.

Les négatifs de `Flow IAT Min` hors `-1` (115 valeurs), les longues amplitudes d’en-tête et les 12 négatifs de `Fwd IAT Min` sont établis au niveau feature/classe train. Leur ligne brute, timestamp et contexte paquet ne sont pas retrouvés.

## Analyse par mécanisme

### Durées, IAT et débits

L’ETL ne crée pas les négatifs finis : il ne fait ni valeur absolue, ni clipping, ni remplacement conditionnel des négatifs. Il transforme les valeurs ±Inf en valeurs manquantes et les impute avec une moyenne train-only. Le jeu préparé ne contient pas de NaN/Inf après ce traitement.

La version publique CICFlowMeter consultée précédemment calcule les durées par différence de timestamps et les IAT par différence timestamp courant/précédent. Elle calcule aussi les débits globaux en divisant directement paquets/octets par la durée en secondes; ces formules peuvent transmettre une durée négative aux débits. Les mesures train corroborent le mécanisme de débit. Toutefois, la version/commit historique ayant généré les CSV locaux n’est pas enregistrée; le code public courant n’est donc pas une preuve de la version historique.

Les timestamps bruts ne sont pas présents dans `train.csv`, et aucune source/ligne brute n’a été reliée. L’hypothèse d’un ordre temporel non monotone ou d’une anomalie de capture est plausible mais non vérifiée. `Flow IAT Min = -1` reste une valeur candidate non documentée; aucune observation brute n’a été retrouvée pour tester son contexte.

### Longueurs d’en-tête et min_seg_size_forward

Les valeurs sont antérieures au scaler B v2 et persistent dans `train.csv`. Les valeurs brutes correspondantes et le champ `headerBytes` paquet ne sont pas reliés. Leur amplitude, compatible avec des anomalies d’entier signé/parser, est un indice empirique, pas une preuve de débordement. Les fichiers PCAP, la version de CICFlowMeter et les conversions d’en-tête d’origine ne sont pas inclus dans les artefacts inspectés.

### Fenêtres initiales TCP

`Init_Win_bytes_forward/backward = -1` est une modalité massive des données train préparées. Les rapports et règles locaux la traitent comme sentinelle candidate, mais ne démontrent pas si elle signifie « absent », « non-TCP », valeur de fenêtre invalide ou autre comportement d’exporteur. La reconstruction de source n’a pas été faite et aucune convention historique n’a été retrouvée dans les artefacts de préparation.

## Bilan de preuve

| Niveau | Conclusions |
|---|---|
| **Preuves directes train-only** | Les comptes, classes et valeurs négatives du tableau sont dans `train.csv`/les partitions train préparées; les comptes et minima concordent entre l’intermédiaire initial et l’union fit+monitor. Les 70 durées négatives s’accompagnent de 70 débits paquets négatifs et 47 débits octets négatifs. |
| **Preuve directe de chaîne ETL** | Le code de nettoyage/scaling ne corrige pas les négatifs finis; les identifiants source/ligne sont temporaires et retirés avant `train.csv`, puis les fichiers de travail sont supprimés. |
| **Observation de source non-ligne** | Les huit CSV locaux contiennent les colonnes et labels attendus selon leur en-tête; aucune ligne de donnée brute n’a été lue dans cette mission. |
| **Hypothèses plausibles** | Timestamps non monotones pour durées/IAT; propagation d’une durée négative vers les rates; erreur de parsing/entier signé d’en-têtes ou de TCP window. |
| **Impossible à confirmer sous les restrictions actuelles** | Fichier brut/numéro de ligne de chaque anomalie; valeurs de timestamp/paquet correspondantes; version exacte de CICFlowMeter; sens sémantique des valeurs -1. |

## Recommandations scientifiques

1. Ne pas annoncer de correspondance fichier/ligne brute pour les anomalies : aucune n’a été prouvée.
2. Maintenir séparées les mesures observées `-1` et les négatifs atypiques. Les exemptions du validateur et l’appellation locale « sentinelle » ne constituent pas une preuve sémantique.
3. Ne pas supprimer, corriger, clipper, prendre la valeur absolue ou imputer les négatifs finis sur la base de cette investigation.
4. Conserver dans les conclusions que les débits négatifs sont compatibles avec la division par une durée négative, tandis que l’origine de la durée reste inconnue.
5. Pour une future traçabilité, conserver un manifeste **train-only** de provenance dès l’étape de dédoublonnage (`source_file`, `source_row`, rang du groupe et hash de ligne) au moment où la partition historique est créée. Ce manifeste doit être produit dans un cadre autorisé définissant clairement comment il évite tout traitement des observations test; il n’est pas créé ici.
6. Identifier séparément le commit/configuration CICFlowMeter historique et obtenir sa documentation/parser avant d’interpréter les fenêtres TCP ou les valeurs d’en-tête extrêmes.

## État de la mission

Ce rapport est le seul fichier créé dans cette mission. Aucun CSV de correspondance n’a été créé car il n’existe aucune paire source/ligne vérifiée. Aucune ligne brute, aucune observation de `test.csv` et aucune valeur du segment test n’ont été consultées ou utilisées. Aucune donnée, configuration, contrainte, règle, script, modèle ou checkpoint n’a été modifié; aucun entraînement ou génération n’a eu lieu.

**Conclusion :** la provenance est confirmée jusqu’à l’intermédiaire train `train.csv` et exclut la préparation B v2 comme cause, mais la provenance brute ligne par ligne reste non résolue sous la contrainte d’utiliser exclusivement les observations train. Aucune correction n’est proposée comme action immédiate. J’attends une autorisation explicite avant toute évolution de méthode, traitement de données, changement de représentation ou reprise des entraînements.
