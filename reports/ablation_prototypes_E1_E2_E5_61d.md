# Prototypes isolés E1, E2 et E5 — CyberVision Gen 61D

**Date : 19 décembre 2026 — implémentation expérimentale, sans entraînement.** Les changements sont limités aux nouveaux modules, tests et à ce rapport. Aucun script historique, configuration, donnée, modèle ou checkpoint existant n’a été modifié. Aucun checkpoint n’a été chargé. `test.csv` n’a pas été lu.

## Fichiers créés

- `src/representations/__init__.py`
- `src/representations/hybrid_prototypes_61d.py`
- `tests/representations/test_hybrid_prototypes_61d.py`
- `reports/ablation_prototypes_E1_E2_E5_61d.md`

L’inventaire a confirmé l’existence du pipeline de préparation, du validateur et des modèles historiques dans `src/`, des configurations dans `configs/`, ainsi que de checkpoints A/B et de pilotes A/B/C dans `models/`. Ils ont été laissés en place. Les prototypes sont autonomes et ne sont appelés par aucun entraînement.

## E1 — transformation signée `asinh`

`SignedAsinhTransform` implémente `z = asinh(x/s)` et son inverse. Pour chaque colonne, `s` est la médiane des valeurs absolues non nulles du tableau fourni; ce choix est robuste au signe et ne s’annule pas lorsque la colonne a une masse de zéros. Si une colonne d’ajustement est entièrement nulle, la méthode refuse de fabriquer une échelle. L’API exige explicitement `partition="train_fit"` et rejette les autres partitions. L’estimation porte sur les valeurs natives que l’appelant fournit; le module ne lit ni données ni fichiers implicitement.

Le calcul NumPy évite le débordement de `x/s` pour les rapports d’échelle très grands. L’inverse lève une erreur si le résultat demandé dépasse la plage float64. Des opérations PyTorch différentiables sont également fournies pour un usage futur, sans intégration aux générateurs.

Vérification réelle à petite échelle : le smoke test a lu seulement les 256 premières lignes de `train_fit.csv`, puis a inversé le scaler sauvegardé, ajusté les échelles sur ces seules lignes et testé les minima/maxima natifs de l’audit train_fit. Échelles obtenues pour ce smoke test, non retenues comme paramètres de modèle : Flow Bytes/s = 735 556,6257; Fwd Header Length = 1 008; Flow Duration = 142 298. Les valeurs extrêmes positives et négatives ont conservé leur signe et passé le round-trip dans la tolérance du test. Une échelle définitive doit être réestimée sur la partition fit selon le protocole qui sera approuvé; les nombres du smoke test sont issus d’un petit échantillon.

## E2 — flags binaires

`BinaryFlagCodec` traite uniquement SYN Flag Count, Fwd PSH Flags, PSH Flag Count et URG Flag Count. L’encodeur vérifie les modalités natives `{0,1}` avec tolérance `1e-6` et produit des sorties binaires. La tête `ConditionalBinaryHead` produit quatre logits depuis un état caché déjà conditionné par la classe; le code n’implémente ni le tronc conditionnel ni un entraînement. `sigmoid` fournit la relaxation différentiable et le décodage dur par seuil de logit renvoie exclusivement 0 ou 1.

La méthode `frequencies_by_class` calcule effectifs et taux par classe. Elle a été vérifiée sur une fixture unitaire à deux classes; l’échantillon réel de 256 lignes a aussi passé encode/décode. Pour le bilan exhaustif train_fit, l’audit exact existant porte sur 12 classes :

| Feature | Taux de zéro selon les classes | Nombre de 1 selon les classes |
|---|---:|---:|
| SYN Flag Count | 63,831–100 % | 0–92 883 |
| Fwd PSH Flags | 63,831–100 % | 0–92 883 |
| PSH Flag Count | 0,037–88,257 % | 395–436 060 |
| URG Flag Count | 52,033–99,998 % | 2–112 200 |

Ces plages proviennent de `feature_support_by_class_61d.csv`; elles illustrent pourquoi la fréquence globale ne suffit pas. Le nouveau code n’a pas relu la partition complète pour les recalculer.

## E5 — triplets conjoints

`TripletCodec` couvre exclusivement les sept groupes demandés : Forward Packet Length, Backward Packet Length, Packet Length, Fwd IAT, Bwd IAT, Active et Idle. Flow IAT est explicitement exclu. L’encodage calcule `g1=mean-min` et `g2=max-mean`, conserve le minimum comme ancre, et encode l’état conjoint avec les bits `(g1 non nul, g2 non nul)` : 0=`00`, 1=`01`, 2=`10`, 3=`11`.

Le défaut `atol=1e-6` reprend la tolérance de l’audit en unités natives. Un gap dont la valeur absolue est au plus cette tolérance est représenté comme nul; c’est une règle explicite du codec, pas une modification des fichiers source. Lors du décodage, les gaps nuls donnent des égalités exactement égales en sortie; les gaps positifs sont conservés. Les valeurs qui violent l’ordre au-delà de la tolérance, les valeurs non finies et les gaps encodés incohérents sont rejetés. Cela préserve les égalités définies par la tolérance d’audit, avec une possible quantification d’au plus `1e-6` sur un écart quasi nul.

La fonction PyTorch utilise un softmax à quatre états et softplus pour les gaps; en mode straight-through, le passage avant choisit un état dur et garde les gradients de la relaxation. Les tests confirment des gaps exactement nuls pour les bits inactifs, l’ordre en sortie, et des gradients finis. Cette relaxation introduit un biais d’estimation. Le gradient penalty WGAN-GP classique peut aussi traverser des points fractionnaires irréalisables dans l’espace discret; son traitement reste à décider avant toute intégration.

## Vérifications effectuées

Commande exécutée : `python -m pytest tests/representations/test_hybrid_prototypes_61d.py -q`.

Résultat final : **20 tests réussis**. Ils couvrent :

- échelles E1 positives et ajustement refusé hors `train_fit`;
- round-trip, signe, minima/maxima extrêmes tirés de l’audit train_fit, valeurs float64 extrêmes et gradients PyTorch finis;
- rejet des colonnes tout-zéro, NaN et Inf;
- validation des modalités E2, décodage dur binaire, fréquences par classe (fixture multi-classe et cohérence des tables exactes train_fit), smoke train_fit réel et dimension/gradient de la tête conditionnelle;
- round-trip de chaque triplet E5 sur un petit échantillon de `train_fit`, les quatre états, zéros, égalités, valeurs négatives d’ancre, ordre, tolérance, entrée invalide, exclusion de Flow IAT et gradients finis.

Une première exécution a échoué parce que les paramètres de scaler sauvegardés sont des dictionnaires indexés par nom de feature, et non des listes. Le helper d’inversion du scaler dans le nouveau module a été adapté à ce format; la suite complète a ensuite réussi. Les données et le fichier de paramètres n’ont pas été modifiés.

## Compatibilité et limites avant intégration

- Les opérations continues `asinh` sont différentiables et bijectives sur les valeurs représentables; elles conservent les négatifs et les valeurs -1. Elles ne garantissent pas la qualité d’apprentissage ni la plausibilité.
- Les têtes binaires prennent un vecteur caché conditionné en entrée, mais ne vérifient pas que le futur tronc incorpore correctement `y`; cette connexion devra être testée lors d’une intégration séparée. Les taux réels très différents par classe rendent le conditionnement important.
- E5 garantit algébriquement l’ordre si les gaps sont non négatifs, et le décodage impose des égalités exactes pour l’état correspondant. L’état straight-through est une approximation d’optimisation; le GP et les marges de distribution doivent être évalués séparément.
- Le codec E5 travaille dans les unités des valeurs fournies. Pour CIC-IDS2017, les tests utilisent les unités natives après inversion du scaler. Une intégration au tenseur standardisé devra définir explicitement l’ordre encode/scaler/décodage et vérifier le round-trip.
- Les fréquences exhaustives des flags viennent des artefacts d’audit antérieurs; seul un petit échantillon `train_fit` a été relu pour le smoke test. Aucun balayage des données complètes n’a été effectué.
- Ces prototypes n’ont pas été entraînés, intégrés, benchmarkés à grande échelle ni évalués en génération. Les 19 tests valident les contrats locaux, pas les performances des modèles A/B/C.

## Décisions à prendre avant entraînement

1. Confirmer l’estimateur d’échelle E1 (médiane des amplitudes non nulles) et décider s’il sera ajusté exactement sur tout `train_fit` ou par une procédure streaming reproductible.
2. Confirmer l’unité et la tolérance E5. Le seuil `1e-6` reprend l’audit, mais transforme en égalité les gaps plus petits ou égaux à ce seuil lors de l’encodage.
3. Choisir plus tard entre états E5 durs, straight-through ou relaxation souple, et spécifier l’espace du gradient penalty pour les dimensions discrètes.
4. Définir la loss/calibration des quatre têtes Bernoulli conditionnelles par classe, sans ajustement fondé sur `train_monitor`.
5. Comparer chaque ablation séparément aux références avec graines et budget appariés avant de connecter les prototypes à A/B/C.

**État final :** prototypes isolés implémentés et 20 tests unitaires réussis. Aucun entraînement, aucune génération, aucun chargement de checkpoint et aucune lecture de `test.csv`. L’intégration aux modèles et tout entraînement attendent une autorisation ultérieure.
