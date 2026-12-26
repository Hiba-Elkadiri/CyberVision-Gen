# Diagnostic du modèle A — Phase 1 : audit

## Verdict

Le modèle A s’entraîne et génère des valeurs finies, mais **sa qualité n’est pas validée**. L’écart aux distributions du train est important, les relations entre variables sont mal reproduites, et les sorties violent les domaines de plusieurs variables. Le contrôle initial surestime toutefois certaines violations : il contient des règles binaires et des comparaisons exactes inadaptées aux variables et aux nombres flottants.

Cet audit n’a modifié ni le modèle ni les partitions, n’a réentraîné aucun modèle, et n’a pas lu le test. Les comparaisons de distributions utilisent un échantillon du train plafonné à 1 000 flux par classe (456 pour Web Attack XSS) et 100 sorties synthétiques par classe.

## 1. Données, unités et transformation inverse

- Le générateur est entraîné sur les 64 colonnes standardisées ; les métriques KS et corrélation comparent les valeurs standardisées du train et du générateur. Les contrôles de domaine portent sur les sorties remises à l’échelle.
- L’inverse appliqué est bien x_brut = x_standardisé × scale + mean, une seule fois, avec les paramètres ajustés sur le train. La formule est correcte.
- L’inverse est calculé en float32 dans generate_model_a.py. En comparant le CSV brut à l’inverse recalculé en float64, l’écart maximal est **13,875 unités** (notamment sur des IAT de grande échelle). Ce n’est pas une double transformation, mais une perte de précision qui peut fausser les contrôles entiers et d’égalité.
- Les sorties générées et standardisées ne contiennent aucune valeur non finie. Aucune adresse IP n’est présente dans les 64 caractéristiques sélectionnées.

## 2. Écart des distributions et classes

La KS est calculée sur les mêmes caractéristiques standardisées. L’écart moyen est **0,499** sur 12 × 64 comparaisons. Les 64 variables ont une KS moyenne par variable supérieure à 0,30 (étendue : **0,327–0,677**) : le problème est général, pas limité à quelques colonnes.

| Classe | KS marginale moyenne |
|---|---:|
| Web Attack XSS | 0,587 |
| PortScan | 0,570 |
| SSH-Patator | 0,562 |
| FTP-Patator | 0,549 |
| Web Attack Brute Force | 0,522 |
| Bot | 0,508 |
| DoS Slowhttptest | 0,476 |
| DoS Hulk | 0,470 |
| DDoS | 0,460 |
| Benign | 0,443 |
| DoS slowloris | 0,434 |
| DoS GoldenEye | 0,406 |

Les variables aux plus grands écarts moyens sont Fwd Header Length.1 (0,677), Bwd Header Length (0,624), min_seg_size_forward (0,623), Active Std (0,621), Subflow Bwd Bytes (0,616), SYN Flag Count (0,610), Active Mean (0,606), Fwd PSH Flags (0,600), Fwd IAT Min (0,598) et Total Backward Packets (0,585). Même la plus faible (Flow Duration, 0,327) reste éloignée.

L’écart de corrélation de Frobenius normalisé est **1,443**. Le calcul compare des données standardisées et des échantillons équilibrés par classe ; aucune variable constante n’a été remplacée par une corrélation nulle. Les corrélations ne sont donc pas cohérentes malgré la transformation linéaire commune.

## 3. Contraintes : domaine réel et limites du validateur actuel

Les définitions CICFlowMeter décrivent les longueurs, durées, nombres de paquets et compteurs de drapeaux comme des mesures ou des nombres d’occurrences. Les quatre champs directionnels Fwd/Bwd PSH/URG Flags sont des **comptes**, pas des indicateurs binaires par définition. Le ratio Down/Up observé est discret ; le code CICFlowMeter effectue une division entière avant conversion en double. Les domaines et règles doivent donc être définis variable par variable, d’après les fichiers et l’extracteur, et non par une règle uniforme. [Définitions CICFlowMeter](https://github.com/jordan178169/CICFlowMeter/blob/master/ReadMe.txt), [calcul CICFlowMeter du ratio Down/Up](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2582-L2588), [description officielle du CICFlowMeter](https://www.unb.ca/cic/research/applications.html).

### Erreurs du contrôle initial

- Il impose Fwd PSH Flags ∈ {0,1}. Sur l’échantillon réel, cette règle signale à tort **92,6 %** des valeurs parce qu’un zéro reconstruit vaut environ 1,39e-17 après inversion. De plus, la définition est un compte d’occurrences, pas une variable binaire. La vérification doit utiliser une tolérance numérique et le domaine entier des comptes.
- Les tests min ≤ moyenne ≤ max utilisent des comparaisons strictes, sans tolérance. Ils marquent en moyenne **19,2 %** des vérifications sur le réel comme violations. Avec une tolérance numérique, aucune violation de ces relations n’apparaît dans l’échantillon réel.
- Le contrôle global actuel marque **99,9 % de l’échantillon réel** invalide ; ce taux n’est donc pas interprétable. Il vérifie également une égalité subflow/total qui n’est pas universelle par définition, car CICFlowMeter décrit certaines variables subflow comme des moyennes.
- Le contrôle ne vérifie pas la borne du port (0–65535), ne vérifie pas le caractère discret du ratio Down/Up, et ne vérifie pas explicitement NaN/Inf. Les sorties vérifiées sont finies ; le validateur doit néanmoins inclure ce contrôle.
- Le réel contient 5 valeurs Flow IAT Min = -1 dans l’échantillon. Comme une durée inter-arrivée est normalement non négative, cette valeur doit être traitée comme une anomalie ou un sentinel à investiguer, pas comme une règle à imposer au générateur sans vérification.

### Violations réelles du générateur après cette vérification

Avec une tolérance numérique, en excluant les fenêtres initiales TCP (Init_Win_bytes_*, où le réel contient le sentinel -1) et en traitant les drapeaux comme des comptes, **toutes les classes générées ont encore des problèmes** : au moins une valeur négative, une valeur non entière dans un champ discret et une violation de relation min/moyenne/max apparaissent dans chaque classe. Les taux par classe sont disponibles dans les calculs d’audit ; le taux de lignes touchées est de 100 % pour chacun de ces trois types.

| Contrôle sur les 1 200 sorties | Résultat observé |
|---|---:|
| Cellules négatives parmi les 62 variables non négatives examinées | 37,8 % |
| Lignes avec au moins une variable de ce groupe négative | 100 % |
| Cellules non entières parmi les variables discrètes examinées | 84,8 % |
| Lignes avec au moins une variable discrète non entière | 100 % |
| Lignes avec min/moyenne/max incohérents | 98,8 % |
| Lignes avec au moins une violation réelle après tolérances | 100 % |

Les plus grands nombres de valeurs négatives concernent Active Std (707/1200), Active Mean (702), SYN Flag Count (701), Bwd Header Length (700), Subflow Bwd Bytes (691), Fwd PSH Flags (679), Active Max (670), Flow Bytes/s (633) et Bwd IAT Min (632). Les variables positives ou de comptage peuvent donc devenir négatives, et les champs de compte peuvent devenir continus.

Autres contrôles de domaine : Destination Port est non entier pour 1 200/1 200 sorties ; **579/1 200** dépassent la plage 0–65535 en comptant les valeurs négatives ou trop grandes. Down/Up Ratio est non entier pour 1 200/1 200 sorties. Ces constats sont calculés sur les sorties brutes enregistrées ; l’arrondi float32 peut masquer certaines fractions sur les variables de très grande échelle.

### Extrêmes et relations liées

| Variable | Réel (échantillon train) | Synthétique |
|---|---:|---:|
| Fwd Header Length.1 min–max | 20–206 384 | −16 001 363–11 034 275 |
| Bwd Header Length min–max | 0–290 600 | −1 003 481–870 144 |
| min_seg_size_forward min–max | 20–44 | −732 141–488 599 |
| Active Std min–max | 0–19 332 362 | −1 123 745–4 601 960 |

Le train présente plusieurs relations exactes ou quasi exactes sur l’échantillon : Fwd Header Length.1 = Fwd Header Length, Avg Fwd Segment Size = Fwd Packet Length Mean, Subflow Fwd Packets = Total Fwd Packets, Subflow Fwd Bytes = Total Length of Fwd Packets, et Subflow Bwd Packets = Total Backward Packets. Subflow Bwd Bytes et Total Length of Bwd Packets sont égaux à 99,99 % dans cet échantillon. Le générateur ne les reproduit pas : par exemple, seules 0,5 % des sorties respectent à 1 % près l’égalité des deux longueurs d’en-tête, et 0,7 % celle de Fwd Bytes/Subflow. Ces dépendances expliquent une partie de l’écart multivarié ; elles doivent être qualifiées comme relations du jeu CICFlowMeter avant d’être imposées comme lois physiques.

Le modèle ne produit **aucun doublon exact** avec le train ni entre les 1 200 sorties. Ce contrôle porte sur l’égalité exacte seulement ; la proximité au plus proche voisin et la diversité intra-classe n’ont pas été mesurées.

## 4. Audit du code et causes probables

- **Générateur :** entrée bruit + embedding de classe ; MLP à trois couches cachées effectives avec LayerNorm/ReLU, sortie linéaire sans borne. C’est cohérent avec des valeurs standardisées non bornées, mais ne peut garantir positivité, intégralité ou bornes après inverse du scaler. La majorité des violations de domaine provient donc bien des sorties du générateur.
- **Critique et pertes :** le critique est conditionné par embedding, sans sigmoid ni normalisation ; la perte est E(fake) − E(real) + 10×GP et la perte G est −E(fake). La gradient penalty interpole réel/faux de même condition et calcule le gradient sur les caractéristiques : l’implémentation est mathématiquement cohérente avec WGAN-GP.
- **Entraînement :** 41 686 flux réels au maximum 5 000 par classe, lots équilibrés, 40 × 50 = 2 000 mises à jour G et 10 000 mises à jour critique. Les « époques » sont 50 étapes échantillonnées avec remise, pas un passage complet du dataset. Le critic loggé inclut déjà la gradient penalty ; l’écart brut D(real)−D(fake) n’est pas sauvegardé, donc les courbes ne suffisent pas à juger la convergence. G passe de −0,958 à 6,718, C total de 1,087 à −2,183, GP de 0,190 à 0,0416 ; aucune valeur n’est NaN/Inf.
- **Normalisation :** les caractéristiques ont des queues lourdes et des échelles très différentes. Le StandardScaler basé sur la moyenne/écart-type et les colonnes redondantes rendent l’apprentissage et les relations exactes difficiles. C’est une cause probable, pas démontrée isolément ; il faudra des expériences contrôlées avant d’adopter une autre transformation.
- **Métriques :** KS, corrélation et doublons comparent les mêmes 64 colonnes standardisées du train et de synthèse. Les contraintes utilisent les données brutes après une inversion. Les unités sont donc cohérentes entre chaque comparaison. Le biais de précision float32 affecte les contrôles bruts, mais n’explique pas les écarts de plusieurs millions ni les différences de KS/corrélation.

## 5. Corrections à étudier ensuite — non appliquées dans cette phase

1. Remplacer le validateur par des règles sourcées, des tolérances, une sortie par classe/variable/type et une distinction entre domaine garanti et relation empirique CICFlowMeter.
2. Faire l’inverse du scaler en float64 ; quantifier explicitement les sentinels -1 avant toute contrainte non négative.
3. Traiter positifs asymétriques, bornes (Destination Port), comptes entiers, ratio discret, drapeaux-comptes et alias/relations exactes par familles de variables. Éviter une sortie linéaire identique sur les 64 variables si une transformation adaptée est justifiée.
4. Conserver A0, puis ne changer qu’un facteur par expérience : transformation/normalisation, contraintes ciblées, puis éventuellement pénalité de corrélation. Recalculer les mêmes métriques et comparer au réel du train uniquement.

**Décision de phase 1 :** A0 est une référence technique, pas un générateur validé. Aucun changement de modèle et aucun entraînement A1/A2/A3 n’ont été faits ici.

## Sources sur les champs CICFlowMeter

- [Canadian Institute for Cybersecurity — CICFlowMeter](https://www.unb.ca/cic/research/applications.html)
- [CICFlowMeter ReadMe — définitions des variables](https://github.com/jordan178169/CICFlowMeter/blob/master/ReadMe.txt)
- [CICFlowMeter BasicFlow.java — calcul du ratio Down/Up](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java#L2582-L2588)

