# Investigation de provenance des valeurs négatives — CIC-IDS2017

## Résumé et périmètre

Analyse en lecture seule des scripts ETL, métadonnées de préparation, rapports de provenance antérieurs, audits train_fit existants et d'une lecture par chunks de `train_fit.csv` reconverti en unités natives par les paramètres B v2. La tolérance de classification du négatif est `x < -1e-6` afin d'écarter les résidus de reconstruction float64 autour de zéro. Les exemples sont limités aux 61 features et au label : aucun identifiant réseau n'est sélectionné. Les CSV CIC bruts existent, mais n'ont pas été ouverts pour cette investigation car aucun identifiant de ligne brute n'est conservé dans `train_fit`; une comparaison sans clé exacte serait une correspondance approximative.

La provenance exacte « fichier source + ligne brute » n'est donc **pas démontrée**. Le rapport de préparation indique 2 830 743 entrées provenant de huit fichiers, 308 381 doublons exacts retirés avant split et un split selon fichiers × labels. `prepare_dataset.py` ajoute temporairement `__source_file`, `__source_row`, `__group_order`, puis retire les fichiers intermédiaires à la fin. Les CSV finaux ne gardent pas ces clés. Le preprocessing B v2 repart de `train.csv`, inverse une fois l'ancien scaler, partitionne train_fit/train_monitor et réajuste StandardScaler sur train_fit. `test.csv` et train_monitor n'ont pas été lus.

## Chaîne numérique et effets possibles

Les scripts utilisent `pd.to_numeric(errors="coerce")`, remplacent les infinis par NaN, imputent les valeurs non finies et standardisent avec un scaler train-only. Le preprocessing B v2 inverse l'ancien scaler puis applique un nouveau scaler. Aucun `abs`, clipping, suppression des signes ou arithmétique de feature engineering n'apparaît dans les étapes de préparation pertinentes. La standardisation centrée peut rendre négatives des coordonnées **standardisées**; après inverse correctement appliqué, les signes natifs sont préservés. La reconstruction float64 produit parfois de minuscules résidus négatifs autour de zéro; ceux-ci sont exclus ici par le seuil 1e-6. Les négatifs importants du tableau ne sont pas expliqués par cette erreur numérique.

Les taux Flow négatifs sont compatibles exactement avec le dénominateur négatif observé : sur 64 lignes train_fit à Flow Duration < -1e-6, les 64 ont Flow Packets/s négatif; les 45 lignes où Flow Bytes/s est négatif font toutes partie de ces durées négatives. Sur les 45 débits bytes négatifs et 64 débits packets négatifs, le taux recalculé comme `(somme octets ou paquets) * 1e6 / Flow Duration` correspond aux valeurs préparées à tolérance numérique 1e-5 relative. Cela soutient un mécanisme arithmétique de durée négative, sans établir pourquoi Flow Duration est négative.

## Statistiques négatives train_fit

Comptes sur 1 589 039 lignes. Voir `results/tables/cic_negative_value_provenance.csv` pour min, quantiles négatifs, taux et comptes `-1`; exemples techniques anonymisés dans `results/tables/cic_negative_trainfit_examples_anonymized.csv`.

| Feature | Négatifs | Taux | Min négatif | Médiane négative | Max négatif | `-1` exact |
|---|---:|---:|---:|---:|---:|---:|
| Flow IAT Min | 2 185 | 0,1375 % | -14 | -1 | -1 | 2 079 |
| Flow IAT Mean | 64 | 0,0040 % | -12 | -1 | -1 | 61 |
| Flow IAT Max | 64 | 0,0040 % | -12 | -1 | -1 | 61 |
| Fwd IAT Min | 10 | 0,0006 % | -12 | -1 | -1 | 8 |
| Fwd IAT Mean / Total | 0 / 0 | 0 % | — | — | — | 0 / 0 |
| Bwd IAT Min / Mean / Total | 0 / 0 / 0 | 0 % | — | — | — | 0 |
| Flow Bytes/s | 45 | 0,0028 % | -261 000 000 | -12 000 000 | -666 667 | 0 |
| Flow Packets/s | 64 | 0,0040 % | -2 000 000 | -2 000 000 | -166 667 | 0 |
| Fwd/Bwd Packets/s | 0 / 0 | 0 % | — | — | — | 0 |
| Fwd Header Length | 30 | 0,0019 % | -32 212 230 000 | -167 770 480 | -11 | 0 |
| Bwd Header Length | 22 | 0,0014 % | -1 073 741 000 | -83 885 181 | -83 885 010 | 0 |
| Min Packet Length | 0 | 0 % | — | — | — | 0 |
| Init_Win_bytes_forward / backward | 509 521 / 727 740 | 32,0647 / 45,7975 % | -1 / -1 | -1 / -1 | -1 / -1 | idem |

Les valeurs négatives des headers forment des magnitudes atypiques; leur forme et leur concentration méritent une provenance spécifique. Les fenêtres TCP `-1` sont très fréquentes mais leur signification n'est toujours pas confirmée par la version exacte d'exporteur.

## Interprétation par groupe

### IAT et Flow Duration

Flow IAT Min comporte 2 185 négatifs (2 079 à -1, autres valeurs jusqu'à -14); Mean et Max ont chacun 64 négatifs, dont 61 à -1. Fwd IAT Min a 10 négatifs (8 à -1); les autres IAT forward/backward demandés n'ont aucun négatif au seuil établi. Les observations sont compatibles avec deltas temporels négatifs ou sentinelles/export spécifiques, mais l'exporteur exact est inconnu et le `-1` n'est pas confirmé comme sentinelle officielle. Les mêmes comptes négatifs ont été signalés dans `train.csv` et train_fit/train_monitor par l'investigation antérieure, ce qui place les motifs avant la seconde normalisation B v2; faute de ligne source, cela ne prouve pas une origine CIC brute précise.

### Débits

Les débits globaux négatifs sont cohérents arithmétiquement avec Flow Duration négative. Les débits directionnels Fwd/Bwd négatifs sont absents de train_fit, cohérent avec la présence d'une garde de durée positive dans le mécanisme de débit directionnel examiné dans l'investigation documentaire précédente. Les débits non finis (NaN/Inf) recensés par le rapport ETL sont un cas distinct des négatifs finis : la préparation les impute; elle ne semble pas produire les négatifs finis.

### Longueurs et en-têtes

Min Packet Length ne comporte pas de négatif train_fit. Les 30 négatifs de Fwd Header Length et 22 de Bwd Header Length sont très rares mais certains ont des amplitudes proches de puissances de deux/signées très grandes. C'est un indice compatible avec overflow ou parseur/accumulateur d'en-têtes atypique, pas une preuve. Aucun cast int32 ou conversion de signe n'est effectué par le pipeline local après la lecture au niveau tabulaire; l'anomalie, si c'est un overflow, précède l'ETL Python.

### Init_Win_bytes

Les valeurs -1 sont conservées par l'ETL et explicitement admises comme sentinelles par un schéma local. Leur fréquence élevée est confirmée, mais la signification « fenêtre TCP indisponible » n'est pas prouvée par la version CICFlowMeter exacte. Elles doivent rester distinctes en représentation, sans leur attribuer de sens confirmé.

## Provenance source et limites

Les huit CSV originaux sont présents localement, mais les données préparées ne conservent pas le tuple fichier-source/ligne brute. Le split/dédoublonnage a pu éliminer des doublons et le mapping temporaire est supprimé par le script. On ne peut donc relier sans ambiguïté une ligne train_fit à une observation brute par simple recherche de valeurs : des lignes peuvent partager les mêmes caractéristiques, les conversions flottantes et le scaler compliquent l'égalité, et les fichiers n'ont pas de clé d'origine dans l'artefact final. Aucun rapprochement approximatif n'a été effectué.

Les résultats disponibles établissent : (1) les valeurs négatives substantielles sont dans le train préparé; (2) la normalisation/inversion B v2 n'est pas une cause plausible des grands négatifs; (3) taux Flow et durées négatifs sont cohérents par calcul. Ils n'établissent pas : le fichier/numéro de ligne brut, le timestamp fautif, la version/commit CICFlowMeter de l'export, ni le sens des valeurs -1.

## Catégorisation et politique candidate

| Catégorie | Features | Position défendable |
|---|---|---|
| A — non-négativité certaine par définition | Min Packet Length; compteurs/longueurs d'octets et de paquets; variance; port borné | Garder une sortie native non négative; pour port utiliser un mécanisme discret borné. Les anomalies headers et débits restent à examiner avant d'étiqueter les lignes sources corrompues. |
| B — non-négativité attendue, anomalies possibles | Flow Duration, IAT hors sentinelle, rates globaux, Fwd/Bwd Header Length, min_seg_size_forward | Ne pas prendre les quelques valeurs négatives comme une modalité fréquente; isoler comme anomalie à investiguer, sans les supprimer ni les réétiqueter automatiquement. |
| C — sentinelle candidate | Flow IAT Min=-1; Init_Win_bytes_*=-1 | Représentation catégorielle séparée candidate, sens non interprété; ne pas confondre -1 avec les autres négatifs. |
| D — relations empiriques | Égalités Subflow/Total et autres relations observées | Rester moniteurs jusqu'à preuve de relation universelle/export stable. |

Pour une A v6 future, considérer des transformations bornées/positives pour features A seulement après vérification support et sémantique; têtes entières/bornées pour ports et compteurs; mécanisme séparé état/modalité pour sentinelles candidates; Flow IAT conjoint (ancre et écarts pour observations ordinaires, état atypique/sentinelle distinct) uniquement après décision documentée sur les négatifs. Aucun de ces changements n'est implémenté ici.

## Décision

**GO conditionnel après investigation supplémentaire.** Les calculs de taux et les résidus ETL sont assez documentés pour cibler une future architecture, mais pas pour justifier une politique définitive sur Flow IAT, les headers extrêmes ou les sentinelles. La provenance exacte ligne brute est impossible avec les artefacts préparés disponibles; il faut conserver un nouveau crosswalk lors d'une future préparation train-only et identifier la version d'exporteur avant de transformer ou d'exclure ces valeurs.
