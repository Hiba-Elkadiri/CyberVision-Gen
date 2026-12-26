# A v6 — revue technique avant implémentation

Date : 19 décembre 2026  
Périmètre : revue documentaire et lecture d'artefacts existants. Aucun code, test, configuration d'entraînement, checkpoint ou échantillon n'a été créé; aucun test ni entraînement n'a été lancé. Aucun accès à `train_monitor` ou `test.csv`.

## 1. Décision exécutive

**NO-GO pour l'implémentation intégrée A v6 et NO-GO pour un smoke à ce stade.** Les 37 features classées P n'ont pas de conflit de signe train_fit au seuil convenu; cependant, la revue a trouvé des préconditions d'architecture non satisfaites :

- la définition GP du protocole reste imprécise pour les variables discrètes et les modalités candidates;
- les composants v5 activent encore E5 sur les sept triplets, tandis que v6 en retient cinq;
- le décodeur v5 ne contraint pas nativement les sorties P à non-négatif ni Destination Port à `[0,65535]`;
- les flags sont continus dans l'entrée du critic durant l'apprentissage v5; la sortie native seuillée n'est pas l'entrée du critic;
- aucun code de modalité séparée `-1` n'existe, et la tolérance `1e-6` ne prouve pas une séparation exacte entre l'atome et toute valeur continue proche;
- les fréquences E5 observées comprennent des états absents ou très rares, ce qui doit être explicité pour les têtes conditionnelles.

**GO conditionnel pour un prototype technique isolé de ces mécanismes**, après spécification des points bloquants ci-dessus. Le test final v5 historique (3 tests passés) ne valide pas A v6 ni les nouveaux chemins. La revue est fondée sur le code et les tableaux existants; elle n'affirme pas avoir vérifié expérimentalement les gradients.

## 2. Périmètre, sources et méthode

Sources consultées en lecture seule :

- [Protocole expérimental v6](A_V6_FINAL_EXPERIMENTAL_PROTOCOL.md)
- [Architecture cible v6](ARCHITECTURE_A_V6.md)
- [Politique des contraintes v6](A_V6_CONSTRAINT_POLICY.md)
- [Provenance des négatifs train_fit](CIC_IDS2017_NEGATIVE_VALUE_PROVENANCE.md) et `results/tables/cic_negative_value_provenance.csv`
- `reports/V5_INTEGRATION_AUDIT.md`, `reports/E5_E1_COMPATIBILITY.md`, `reports/V5_GENERATION_VALIDATION.md`
- `src/representations/hybrid_prototypes_61d.py`
- `src/models/conditional_wgan_gp_hybrid_v3.py`, `conditional_wgan_gp_hybrid_v4.py`, `conditional_wgan_gp_hybrid_v5.py`
- `src/training/train_hybrid_v5.py`, `src/training/train_hybrid_v3.py`
- `tests/models/test_hybrid_v5_technical.py` (lecture seule; non exécuté)
- `configs/plausibility_constraints_v2_2_proposed.json`
- `results/tables/feature_support_exact_61d.csv`, `feature_support_by_class_61d.csv`, `e5_state_frequencies_train_fit_by_class.csv`

Pour P et les sentinelles, j'ai filtré les lignes des tableaux existants dont `source=train_fit`; je n'ai pas ouvert de CSV train/monitor/test. Les minima ci-dessous sont les minima natifs reconstruits depuis le train_fit préparé et ses paramètres de scaler. Des résidus float64 très proches de zéro subsistent; le compte de négatifs demandé est celui de l'audit à `x < -1e-6`.

## 3. Gradient penalty : définition, chemin réel et décision

### 3.1 Tenseurs réellement utilisés par v5

Dans le chemin v5 existant, le critic attend un tenseur `[batch,61]` :

- **Réel** : le runner lit train_fit, inverse le scaler affine sauvegardé pour revenir aux unités natives, ajuste E1 sur un réservoir train_fit seulement, transforme les 57 colonnes hors flags par `asinh(x / s_j)`, puis place les quatre flags E2 natifs `{0,1}` dans les colonnes correspondantes. Ce tenseur est transmis au critic.
- **Généré pendant l'apprentissage** : le générateur produit les 57 colonnes continues encodées; le décodeur inverse E1, applique STE aux champs entiers, décode E5, puis réapplique E1. Les quatre colonnes de flags transmises au critic sont toutefois `sigmoid(logits)` : elles sont dans `[0,1]`, mais ne sont généralement pas binaires. La méthode `native_output()` seuillée est utilisée pour export, pas par `forward()` durant l'apprentissage.
- **Critic** : `HybridCriticV3/V5` concatène ce vecteur de 61 coordonnées à l'embedding de classe. La classe reste fixe pour réel/faux et pour l'interpolation.

Notation : `x_r, x_g ∈ R^61`, `y` classe. Le v5 courant utilise `x̂ = ε x_r + (1−ε)x_g`, `ε~U(0,1)`, puis

`GP_full = E[(||∇_{x̂} D(x̂,y)||₂ − 1)²]`.

La fonction v5 `gradient_penalty_hybrid_v3` prend la norme sur **les 61 coordonnées**. Elle interpole donc les colonnes entières/binaire comme des réels. `gradient_penalty_continuous_only` interpole aussi toutes les coordonnées, puis masque uniquement la norme; ses coordonnées discrètes restent à des valeurs intermédiaires hors support.

### 3.2 Séparation GP / STE du générateur

Lors de l'update du critic, `fake` est calculé sous `no_grad`; le GP dérive le score du critic par rapport à une feuille `x̂`, pas à travers le générateur. Les STE du générateur n'interviennent pas dans cette dérivée GP.

Lors de l'update du générateur, le GP n'est pas utilisé dans le runner v5. Le gradient suit `−D(G(z,y),y)` vers les sorties du générateur : `ste_round(x)=x+(round(x)-x).detach()` transmet un gradient identité de substitution à l'arrondi; le gradient E1 inverse/transformation le multiplie ensuite par sa dérivée. C'est un estimateur biaisé, et non la dérivée de l'arrondi discret réel. `round` peut avoir un gradient surrogate non nul tout en ayant un gradient final nul/très petit après une transformation saturée, un état E5 inactif ou des poids du réseau. Le rapport v5 indique des gradients finis sur petits fixtures, mais le test autorise `grad is None` et ne vérifie pas une norme non nulle par tête/coordonnée. **Je ne peux donc pas déclarer le gradient utile sur chaque composant v6 comme vérifié.**

### 3.3 Risques et définition recommandée

Risques confirmés par la forme du code :

- GP_full pénalise les gradients dans des dimensions entières/flags, et construit des points non entiers et des flags fractionnaires. Il règle ainsi la pente d'un prolongement du critic hors du support observé; ce n'est pas une métrique intrinsèque aux données mixtes.
- La norme euclidienne sur les sorties E1 est explicite, mais les 57 coordonnées E1 ne sont pas standardisées à variance comparable après l'asinh. Certaines coordonnées peuvent dominer la norme; la transformation E1 seule ne prouve pas l'équilibrage des gradients.
- Le GP « continuous only » existant n'évite pas l'interpolation discrète. Pour `Flow IAT Min=-1`, l'interpolation entre le token et une valeur ordinaire traverse en plus des valeurs qui ne correspondent à aucune branche.

**Définition principale recommandée pour le prototype isolé : GP conditionnel en espace 61D E1 existant, explicitement déclaré comme métrique de relaxation.** Garder `y` fixe, utiliser `x̂=εx_r+(1−ε)x_g` et la norme sur les 61 coordonnées, exactement selon la formule ci-dessus. Calculer et rapporter aussi les normes par familles (28 coordonnées continues, 29 entiers non binaires, 4 flags) et par tête; ces sous-normes sont des diagnostics, elles ne remplacent pas le terme défini. Cette option garde une référence WGAN-GP simple et comparable à v5, sans prétendre être une métrique exacte de l'espace discret.

**Une seule variante : GP conditionnel sur tranche continue avec coordonnées discrètes fixées.** À chaque interpolant, choisir les champs entiers non binaires, flags et branches/sentinelles à une extrémité et les garder exactement fixes; interpoler seulement les coordonnées continues autorisées et calculer la norme uniquement sur ces coordonnées. Pour les cinq triplets E5, ne pas interpoler séparément un milieu avec min/max d'un état différent : soit geler l'ensemble du triplet dans ce GP, soit le représenter/interpoler dans ses coordonnées ancre-état-écarts avec état fixé. Pour le tout premier prototype, geler les cinq triplets et le champ Flow IAT Min quand une extrémité est la modalité `-1`; cela limite les dimensions pénalisées et doit être signalé comme tel.

Cette variante contrôle moins les directions discrètes; GP_full contrôle des interpolations hors support. **Aucune des deux ne peut être sélectionnée par la loss seule.** Avant intégration d'entraînement, le contrat v6 doit fixer laquelle est primaire, le masque exact, l'échelle des coordonnées, le traitement des états E5 différents et les diagnostics par tête. Le protocole existant, qui dit seulement « interpolation normalisée et relaxation pré-quantifiée », ne suffit pas.

## 4. E1, STE et E5 : preuves et incompatibilités

### 4.1 E1 et intégralité

`SignedAsinhTransform` applique feature par feature `asinh(x/s)` et son inverse, avec `s` médiane des valeurs absolues non nulles du fit. `fit(..., partition="train_fit")` refuse les autres partitions. La fonction est strictement croissante en arithmétique exacte et conserve le signe.

Dans v5, les 29 variables déclarées entières hors des quatre flags sont reconstruites dans l'espace natif puis quantifiées avec le STE avant d'être réencodées E1; les coordonnées entières prises dans les têtes E5 sont quantifiées dans `_decode_triplet`. `native_output()` renvoie ainsi des valeurs exactement entières en forward pour les 33 champs déclarés entiers : les 29 via round/E5, les 4 flags par seuil `{0,1}`. Le test existant contient une assertion `torch.equal(out, out.round())` sur la liste entière. Ce fait est établi par lecture du code et la couverture rapportée des tests v5, pas par une exécution dans cette mission.

L'arrondi natif ne supprime pas les valeurs négatives de grands modules : le chemin est signé et aucun clamp positif global n'est appliqué dans v5. Les petites valeurs signées d'un entier peuvent être arrondies à zéro; c'est la quantification déclarée. Le test existant démontre une ancre négative E5 sur fixture, mais ne démontre pas la conservation statistique des négatifs ni la plage des excursions A.

Risques numériques non fermés : l'inverse Torch est calculé en float64, mais sa branche exponentielle ne lève pas d'exception contrôlée comme la version NumPy; des activations très grandes peuvent produire `Inf`. La forme v5 de l'ancre E5 utilise directement `scale * sinh(raw)` et peut également déborder. Les tests vus vérifient la finitude sur leurs fixtures, pas une plage extrême garantie.

### 4.2 E5 conservé, égalités, ordre et incompatibilité de subset

`TripletCodec` code une ancre minimum, deux écarts et quatre états; `differentiable_from_logits` utilise softmax + argmax straight-through et softplus. Le forward du décodeur v5 respecte min ≤ mean ≤ max pour ses groupes, rend les égalités associées à l'état choisies exactement, et ses règles d'arrondi conservent l'ordre des extrema entiers. Les tests v5 couvrent les 4 états et les groupes mixtes/continus sur petits tenseurs; le rapport historique indique des gradients finis, mais pas des gradients non nuls et bien conditionnés sur toutes les têtes.

Deux limites empêchent de transférer ces conclusions sans changement à A v6 :

1. `TRIPLETS` et `HybridGeneratorV5` sont codés pour les **sept** triplets : Fwd IAT et Bwd IAT sont encore des têtes E5. Le rapport final v6 n'en retient que cinq. Il faut un sous-ensemble explicite et déplacer Fwd/Bwd IAT vers les têtes A signées; cela n'existe pas aujourd'hui.
2. L'encodeur traite `|écart| <= 1e-6` comme égalité et remplace cet écart par zéro. Le décodage d'un état égal produit exactement une égalité, mais le round-trip des données originales n'est pas exact pour un écart réel non nul inférieur ou égal à `1e-6`. La règle est une quantification de représentation, pas une preuve que les valeurs étaient exactement égales. Les fréquences E5 existantes utilisent cette tolérance.

Les statistiques train_fit existantes montrent aussi que les états sont inégalement soutenus : les trois triplets de longueur observés ont les états 0 et 3, tandis que 1 et 2 ne sont pas observés dans ce tableau; pour Active, état 1 est singleton et état 2 absent; Idle utilise les quatre états mais avec fréquences très asymétriques. Le softmax à quatre états peut malgré tout produire des états non observés par classe. Il faut mesurer ce support par classe et décider de publier ou contraindre les états non observés, sans les masquer.

Enfin, E5 v5 ne garantit pas à lui seul le domaine P : l'ancre est reconstruite comme `scale*sinh(a)` et peut être négative. Les triplets de longueur P et Active/Idle exigent une ancre ≥0 par paramétrisation, sans post-clipping. Le générateur v5 ne fait pas cette projection. Les écarts d'Active/Idle sont positifs sauf lorsqu'un état égal les met à zéro; cette partie est cohérente avec les égalités, sous réserve de l'ancre.

### 4.3 E2 flags

`HybridGeneratorV5.forward()` transmet les quatre probabilités sigmoid au critic. `native_output()` seuillé donne des bits durs uniquement hors apprentissage; le seuil n'a pas un gradient straight-through dans ce chemin. Donc le fait que l'export v5 soit binaire ne prouve pas que le critic et le GP d'entraînement voient des flags durs. Pour v6, un forward hard `{0,1}` + gradient STE est nécessaire si l'invariant binaire doit valoir dans la sortie du générateur présentée au critic; le GP doit toutefois exclure ou traiter explicitement ces coordonnées selon la définition retenue.

Autre réserve sémantique : les données train_fit ont uniquement 0/1 pour les quatre colonnes, mais `PSH Flag Count`, `SYN Flag Count` et `URG Flag Count` sont nommées comme des comptes. La section `feature_profile.feature_types.binary` du JSON v2.2 est vide; le caractère binaire provient des prototypes E2 et du support CIC observé, pas d'une règle physique universelle établie par ce schéma. Le domaine E2 est donc **profil dataset**, conditionnel à la lignée de données, particulièrement pour ces trois colonnes.

## 5. Audit des 37 features P sur train_fit

Toutes les lignes du tableau ci-dessous viennent de `feature_support_exact_61d.csv`, `source=train_fit`. Le compte négatif applique `x < -1e-6`. Le minimum est le minimum natif reconstruit; une valeur affichée très légèrement négative ne constitue pas un négatif compté. Type entier vient de `integer_valued` du schéma local; les flags sont indiqués comme entier/indicateur.

| Feature P | Négatifs (<−1e-6) | Minimum natif reconstruit | Type | Domaine v6 proposé | Justification |
|---|---:|---:|---|---|---|
| Active Max | 0 | 1.1642e-10 | continu | ≥0 | Maximum de durée. |
| Active Mean | 0 | 4.3656e-11 | continu | ≥0 | Moyenne de durée. |
| Active Min | 0 | 5.8208e-11 | continu | ≥0 | Minimum de durée; ordre E5. |
| Active Std | 0 | 2.9104e-11 | continu | ≥0 | Écart-type. |
| Average Packet Size | 0 | −2.8422e-14 | continu | ≥0 | Moyenne de tailles; résidu float64, sous seuil. |
| Bwd Packet Length Max | 0 | 2.2737e-13 | entier | entier ≥0 | Longueur maximale en octets. |
| Bwd Packet Length Mean | 0 | 5.6843e-14 | continu | ≥0 | Moyenne de tailles. |
| Bwd Packet Length Min | 0 | 7.1054e-15 | entier | entier ≥0 | Longueur minimale en octets. |
| Bwd Packet Length Std | 0 | 5.6843e-14 | continu | ≥0 | Dispersion de tailles. |
| Bwd Packets/s | 0 | 1.8190e-12 | continu | ≥0 | Débit directionnel de compteurs; aucune valeur négative observée. |
| Destination Port | 0 | 3.6380e-12 | entier | entier [0,65535] | Identifiant de port 16 bits; borne locale du schéma. |
| Fwd Packet Length Max | 0 | 0 | entier | entier ≥0 | Longueur maximale en octets. |
| Fwd Packet Length Mean | 0 | 1.4211e-14 | continu | ≥0 | Moyenne de tailles. |
| Fwd Packet Length Min | 0 | 7.1054e-15 | entier | entier ≥0 | Longueur minimale en octets. |
| Fwd Packet Length Std | 0 | 1.4211e-14 | continu | ≥0 | Dispersion de tailles. |
| Fwd Packets/s | 0 | 1.4552e-11 | continu | ≥0 | Débit directionnel de compteurs; aucune valeur négative observée. |
| Fwd PSH Flags | 0 | 2.7756e-17 | entier/flag | profil {0,1} | Support dataset observé; la définition compteur n'établit pas une loi universelle binaire. |
| Idle Max | 0 | 3.7253e-09 | continu | ≥0 | Maximum de durée. |
| Idle Mean | 0 | 5.5879e-09 | continu | ≥0 | Moyenne de durée. |
| Idle Min | 0 | 3.7253e-09 | continu | ≥0 | Minimum de durée; ordre E5. |
| Idle Std | 0 | 2.3283e-10 | continu | ≥0 | Écart-type. |
| Max Packet Length | 0 | 2.2737e-13 | entier | entier ≥0 | Longueur maximale en octets. |
| Min Packet Length | 0 | 3.5527e-15 | entier | entier ≥0 | Longueur minimale en octets. |
| Packet Length Mean | 0 | 2.8422e-14 | continu | ≥0 | Moyenne de tailles. |
| Packet Length Std | 0 | 5.6843e-14 | continu | ≥0 | Écart-type de longueurs. |
| Packet Length Variance | 0 | 3.4925e-10 | continu | ≥0 | Variance non négative par définition. |
| PSH Flag Count | 0 | 0 | entier/flag | profil {0,1} | Support dataset; nom de compte ne prouve pas une borne universelle à 1. |
| Subflow Bwd Bytes | 0 | 5.0204e-10 | entier | entier ≥0 | Compte d'octets. |
| Subflow Bwd Packets | 0 | 8.8818e-14 | entier | entier ≥0 | Compte de paquets. |
| Subflow Fwd Bytes | 0 | 6.8212e-13 | entier | entier ≥0 | Compte d'octets. |
| Subflow Fwd Packets | 0 | 1 | entier | entier ≥0 | Compte de paquets. |
| SYN Flag Count | 0 | 2.7756e-17 | entier/flag | profil {0,1} | Support dataset; les retransmissions empêchent d'en faire une loi universelle sans exporter. |
| Total Backward Packets | 0 | 8.8818e-14 | entier | entier ≥0 | Compte de paquets. |
| Total Fwd Packets | 0 | 1 | entier | entier ≥0 | Compte de paquets. |
| Total Length of Bwd Packets | 0 | 4.0745e-10 | entier | entier ≥0 | Total d'octets. |
| Total Length of Fwd Packets | 0 | 1.3642e-12 | entier | entier ≥0 | Total d'octets. |
| URG Flag Count | 0 | 2.7756e-17 | entier/flag | profil {0,1} | Support dataset; domaine non universel si le champ compte plusieurs paquets. |

### Résultat de cet audit P

- **37/37** features ont `negative_count=0` sous `−1e-6` dans la table train_fit.
- Il n'y a pas de contradiction de signe négatif train_fit non expliquée dans ces 37 lignes. Les minima comme `−2.84e-14` sont des résidus de reconstruction et restent au-dessus du seuil d'audit.
- Les longueurs, comptes d'octets/paquets, variance, écarts-types et port ont une justification de domaine forte. Les valeurs réelles brutes demeurent conservées; ce constat ne prouve pas la qualité de toute observation source.
- Les quatre contraintes binaires ne sont pas au même niveau de preuve : `Fwd PSH Flags` et les trois `* Flag Count` ont 0/1 dans le profil train_fit, mais les trois colonnes nommées « Count » ne sont pas garanties binaires par leur nom physique. Le schéma v2.2 `binary=[]` le confirme comme absence de déclaration formelle. **Binarité P est conditionnelle au contrat CIC-IDS2017 retenu**, pas une loi générale du trafic. Cela doit apparaître comme limite explicite.

## 6. Modalités `-1` : supports et conditions de séparation

Les comptes proviennent du tableau de provenance natif et du tableau train_fit par classe. Le libellé `−1` désigne ici la valeur reconstruite située à moins de 1e-6 de −1, pas une égalité vérifiée aux octets de la source. Les autres négatifs de Flow IAT Min sont `negative_count − sentinel_minus1_count`. Les deux Init_Win n'ont aucun autre négatif substantiel dans les comptes existants.

| Classe train_fit | Flow IAT Min modalité candidate près de `−1` / classe (%) | Autres Flow IAT Min négatifs | Init_Win forward token `−1` / classe (%) | Init_Win backward token `−1` / classe (%) |
|---|---:|---:|---:|---:|
| BENIGN | 1 957 / 1 320 781 (0,1482 %) | 96 | 509 520 / 1 320 781 (38,5772 %) | 693 900 / 1 320 781 (52,5371 %) |
| Bot | 0 / 1 230 (0 %) | 0 | 0 / 1 230 (0 %) | 0 / 1 230 (0 %) |
| DDoS | 9 / 80 650 (0,0112 %) | 1 | 0 / 80 650 (0 %) | 27 835 / 80 650 (34,5133 %) |
| DoS GoldenEye | 3 / 6 480 (0,0463 %) | 0 | 0 / 6 480 (0 %) | 1 905 / 6 480 (29,3981 %) |
| DoS Hulk | 106 / 108 895 (0,0973 %) | 9 | 0 / 108 895 (0 %) | 1 215 / 108 895 (1,1158 %) |
| DoS Slowhttptest | 0 / 3 293 (0 %) | 0 | 0 / 3 293 (0 %) | 1 743 / 3 293 (52,9305 %) |
| DoS slowloris | 0 / 3 392 (0 %) | 0 | 0 / 3 392 (0 %) | 1 070 / 3 392 (31,5448 %) |
| FTP-Patator | 2 / 3 738 (0,0535 %) | 0 | 0 / 3 738 (0 %) | 35 / 3 738 (0,9363 %) |
| PortScan | 0 / 57 216 (0 %) | 0 | 1 / 57 216 (0,0017 %) | 18 / 57 216 (0,0315 %) |
| SSH-Patator | 2 / 2 028 (0,0986 %) | 0 | 0 / 2 028 (0 %) | 7 / 2 028 (0,3452 %) |
| Web Attack � Brute Force | 0 / 926 (0 %) | 0 | 0 / 926 (0 %) | 0 / 926 (0 %) |
| Web Attack � XSS | 0 / 410 (0 %) | 0 | 0 / 410 (0 %) | 12 / 410 (2,9268 %) |
| **Total** | **2 079 / 1 589 039 (0,1308 %)** | **106** | **509 521 / 1 589 039 (32,0647 %)** | **727 740 / 1 589 039 (45,7975 %)** |

Séparation et gradients :

- Le code v5 actuel contient **aucun** encodeur/décodeur catégoriel pour ces trois états `−1`; le `-1` est simplement passé dans le scalaire signé E1 (Flow IAT Min) ou entier STE (fenêtres) comme toute valeur. Le masking du validateur n'est pas une représentation générative.
- L'audit disponible isole des valeurs reconstituées à `−1` via une tolérance `1e-6`; il ne fournit pas la distance au token du plus proche autre négatif/positif pour chacune des classes. Avec Flow IAT Min continu, une simple tolérance de `1e-6` peut attribuer à tort une valeur ordinaire très proche de `−1` à la modalité; l'égalité mathématique ne peut pas être récupérée avec certitude après l'inverse-scaler seul.
- Les fenêtres sont entières dans le profil : `−1` est distinct de tout autre entier négatif (`−2`, etc.) sous une tolérance bien inférieure à 1. Les audits constatent que les négatifs observés sont les `−1`; la branche ordinaire candidate `[0,65535]` et sa portée doivent néanmoins rester une hypothèse de représentation documentée.
- Une tête Bernoulli/softmax ST pour le token pourrait transmettre un gradient surrogate; aucun prototype ni test ne mesure gradient de sélecteur, valeur de branche, non-finitude, fréquence ou collapsus. Quand la branche continue vaut elle-même proche de `−1`, le gradient du sélecteur peut devenir très petit; les modes restent numériquement confondus dans le CSV natif.
- Pour assurer la distinction à l'export, il faut soit un indicateur catégoriel exportable hors des 61 variables (ce qui change le livrable), soit réserver au mode ordinaire un support qui n'intersecte pas la tolérance de reconnaissance de `−1`. Cette dernière restriction est à justifier par les supports train_fit et ne doit pas être implémentée en clipping.

**Conclusion S : condition préalable non satisfaite.** Les fréquences conditionnelles sont documentées, mais le séparateur exact et sa relaxation STE ne sont pas implémentés ou vérifiés. Flow IAT Min doit rester en NO-GO pour cette branche jusqu'à spécification d'une règle d'identification exacte qui ne fusionne pas les autres négatifs.

## 7. Destination Port — recommandation de prototype

| Représentation | Coût/gradient | Fidélité et risques |
|---|---|---|
| Entier borné STE scalaire | Une sortie; faible coût. Borne par sigmoid peut saturer près de 0/65535; STE donne un gradient biaisé. | Donne une géométrie ordinale au port. Ports adjacents proches dans la loss alors que le champ est nominal; risque de concentration et de perte des fréquences/catégories rares. |
| Softmax catégoriel 65 536 | Grand output head (taille paramètres `hidden_dim × 65 536`, plus états Adam; logits batch 8 = 524 288 flottants). Gradients exacts sur logits avant sampling, mais sampling dur réclame ST/Gumbel. | Respecte le caractère nominal sans métrique ordinale; support par classe clairsemé, forte mémoire du modèle/optimiseur et risque de mode collapse/modalités jamais apprises. |
| Hiérarchique 16 bits | 16 sorties (ou décodeur conditionnel autoregressif); espace de tête léger; seuil/ST peut transmettre un gradient à chaque bit. | Représente exactement `[0,65535]` sans supposer l'adjacence ordinale; la dépendance entre bits doit être apprise. Les bits de poids élevé peuvent dominer si le critic ne reçoit que la valeur entière; préférer présenter les 16 bits au critic ou pondérer explicitement. Risque de combinaisons/distributions de ports incorrectes. |

**Recommandation unique pour un prototype technique isolé : représentation hiérarchique 16 bits avec forward dur et relaxation ST des 16 bits, transmis au critic sous forme de code binaire.** Elle évite 65 536 logits et n'impose pas à priori que la distance 80↔81 soit comparable à 80↔8080. Le critic doit recevoir les bits, pas seulement leur somme entière, sinon l'avantage nominal disparaît et les bits de poids fort risquent de dominer.

Cette recommandation n'est pas validée par un entraînement. Le prototype doit vérifier que les 16 bits reconstituent exactement tout entier de `[0,65535]`, les gradients par bit sont finis et utiles, les fréquences et cardinalités par classe sont fidèles, et le taux de duplication reste acceptable. Un softmax 65k demeure la comparaison conceptuelle si le code hiérarchique déforme les distributions; un STE scalaire n'est pas recommandé comme choix nominal par défaut.

## 8. Tableau des décisions par composant

| Composant | Statut | Motif / porte de sortie |
|---|---|---|
| Données natives des 37 P : signe et minimum | **GO** | 37/37 comptes négatifs nuls sous `−1e-6`; résidus proches de zéro identifiés. Pas de filtrage ni de réparation. |
| Non-négativité P longueurs, compteurs, statistiques | **GO conditionnel** | Définitions mathématiques/physiques fortes; construire en native et tester zero/near-zero et gradients. |
| Binarité des quatre E2 | **GO conditionnel** | Support observé 0/1; schema feature_type.binary vide; trois colonnes sont des compteurs, sémantique source à confirmer. Domaine dataset, pas vérité universelle. |
| E1 signé + STE entier (29 non-binaire) | **GO conditionnel** | Les assertions v5 couvrent sortie native entière et des gradients finis sur fixtures; pas de preuve de gradient non nul/robuste sur toutes les têtes ni de tenue sous extrêmes. |
| E5 packet lengths + Active/Idle | **GO conditionnel** | Ordre/états couverts par v5 sur les 7 groupes; v6 doit créer le subset 5, ancre P non-négative et décider du seuil d'égalité 1e-6 qui est lossy sous ce seuil. |
| Suspension E5 Fwd/Bwd IAT | **GO** | Cohérente avec la politique finale; code v5 reste incompatible, doit les replacer dans A signé. |
| Flow IAT Min et sentinelles `−1` | **NO-GO** | Aucun encodeur de modalité; tolérance + support continu peut confondre token et valeur proche; gradient STE non vérifié. |
| Init_Win `−1` | **GO conditionnel** | Fréquences classe documentées et token entier distinct; branches/modalité non implémentées et domaine `[0,65535]` est une hypothèse locale de représentation. |
| Destination Port | **GO conditionnel pour prototype 16 bits** | Domaine sûr; code hiérarchique recommandé, diversité/gradient/fréquences non vérifiés. |
| Gradient penalty | **NO-GO d'intégration** | Formula GP_full établie comme référence mais métrique mixte hors support; variante continuous-only existante interpole encore le discret; choix v6 et métriques de gradient ne sont pas arrêtés. |
| Évaluation v2.2 + P/A/S/E distincte | **GO** | Compatible si v2.2 reste inchangé et les taux ne sont jamais fusionnés. |

## 9. Décision globale, problèmes restants, smoke

### GO / NO-GO global

**NO-GO pour implémenter maintenant le modèle A v6 intégré.** Les négatifs P ne bloquent pas : l'audit descriptif des 37 features passe au seuil indiqué. Ce qui bloque est le passage du protocole à un contrat d'architecture vérifiable : GP sur données mixtes, token Flow IAT Min exact, flags réellement durs au forward d'entraînement, sélection des 5 E5, support de leurs états rares, ancre positive, et route Destination Port 16-bit.

**GO conditionnel pour des prototypes techniques isolés**, sans entraînement, une fois le contrat GP et le discriminateur catégoriel figés. Les points de revue listés dans les conditions d'arrêt doivent ensuite être testés par fixtures avant toute mise à jour de poids.

### Smoke futur

**NO-GO pour l'autorisation future d'un smoke sur les preuves actuelles.** Il faudra auparavant :

1. arrêter le masque GP précis, le repère utilisé, la gestion des états E5 et des sentinelles dans chaque interpolant;
2. vérifier une extraction non ambiguë des trois modalités `−1` et choisir l'intervalle/support ordinaire de Flow IAT Min sans avaler un autre négatif;
3. implémenter le subset E5 des cinq groupes, l'ancre native P positive et E2 hard-forward/ST;
4. valider Destination Port 16-bit et les paramètres de génération native;
5. vérifier gradients finis **et attendus non nuls** par tête, sans prétendre que l'identité STE est un gradient du vrai quantificateur;
6. refaire une revue statique train_fit-only, chemins de données, seuils RAM, sorties neuves et double rapport v2.2/P-A-S-E;
7. demander et recevoir une autorisation explicite du smoke après ces vérifications.

Un éventuel smoke doit rester un test technique court et distinct de l'évaluation scientifique. Les sorties v5 restent la référence défavorable connue : 60/60 invalides v2.2, notamment 529 violations de non-négativité, 8 Flow IAT Min négatifs non-token, 60 ordres Flow IAT et une borne de port.

## Limites

Cette revue s'appuie sur les audits train_fit stockés, pas sur une nouvelle lecture des CSV. Les exports CICFlowMeter historiques ne sont pas reliés à des lignes brutes, et la version de l'exporteur n'est pas établie. Les fréquences de support observé ne prouvent pas les domaines universels. Aucune mesure de gradient spécifique v6 n'a été exécutée; aucune propriété empirique v6 n'est revendiquée.


