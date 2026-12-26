# Plan d’ablation des représentations hybrides — 61D

**Statut : protocole proposé, aucune expérience lancée.** Données autorisées dans un futur essai : `train_fit` pour ajuster, `train_monitor` uniquement pour suivi et validation descriptive. `test.csv` reste réservé et ne doit jamais être lu pour ces ablations.

## 1. Protocole commun

### Conditions fixes

- Conserver A0 et ses artefacts comme référence historique immuable. Toute expérience éventuelle utilise une nouvelle configuration et de nouveaux artefacts versionnés.
- Garder fixes, autant que possible, split de classes, latent, batch, mises à jour critic, optimiseur, nombre d’updates, budget matériel et graines appariées.
- Ajuster sur `train_fit` seulement les paramètres de transformations, bins, seuils et vocabulaires. Geler ces paramètres; `train_monitor` n’ajuste aucun choix d’entraînement.
- Ne pas nettoyer, écrêter, prendre la valeur absolue, arrondir à titre correctif, supprimer ou imputer une anomalie. Le décodage défini par une représentation doit être audité explicitement.
- Garder les tableaux par classe; ne pas masquer les classes rares dans les agrégats.

### Mesures communes

1. **Plausibilité** : violations par règle/famille et classe; distinguer règles structurelles étayées, contrôles empiriques et anomalies/sentinelles non résolues.
2. **Marginales** : cardinalité/support, taux de chaque modalité basse cardinalité, zéros, quantiles 1/5/25/50/75/95/99, extrêmes, KS/Wasserstein/JSD par classe.
3. **Dépendances** : distances de matrices Pearson/Spearman, globalement et par classe si effectif suffisant; cohérence des corrélations entre têtes.
4. **Triplets** : quatre états d’égalité conjoints, égalités exactes, distribution des deux gaps et ordre par classe. Flow IAT rapporte explicitement le dénominateur de l’audit et les candidats `-1`.
5. **Diversité et doublons** : diversité/support générés, doublons exacts internes et vs train_fit/train_monitor, puis voisins proches avec une métrique fixée à l’avance. Aucun test n’intervient.
6. **Optimisation** : pertes par tête et adversariales, GP, normes/cosinus des gradients, NaN/Inf et fréquence d’activation des modalités.
7. **Utilité aval** : phase séparée, après autorisation; mêmes RF/GB/MLP et régime réduit, test réel conservé indépendant jusqu’à l’évaluation finale autorisée. Ce plan ne réalise pas cette phase.

### Coût relatif

Les coûts ci-dessous sont des estimations qualitatives, pas des mesures machine : **faible** = proche du MLP actuel; **modéré** = activations/logits additionnels; **élevé** = gros vocabulaire, softmax ou ablation intégrée multi-seed. Une tête dense pour Destination Port (cardinalité potentiellement très élevée) peut consommer beaucoup de mémoire et de calcul; préférer bins adaptatifs testés à une sortie one-hot complète. Un benchmark séparé sera nécessaire avant l’entraînement.

## 2. Expériences indépendantes

| ID | Features | Changement conceptuel | Données/ajustement | Mesures et critère de décision proposé | Coût |
|---|---|---|---|---|---|
| E0 — référence | 61 | A0 continu comme point d’ancrage; comparaison aux artefacts existants sans les modifier, ou répétition uniquement si autorisée. | Fit; monitor descriptif. | Établir protocole, fidélité, validité, diversité et coût. Comparaison valide seulement si artefacts/configs sont traçables. Les pilotes courts ne concluent pas à la convergence. | Faible à modéré |
| E1 — transformation signée robuste | Continues à queues lourdes, priorité Flow Duration/IAT, rates et headers atypiques. | Identité vs `asinh(x/s)` bijective, `s` fit-only; aucun clipping et signe conservé. | Échelle sur fit; monitor descriptif. | Round-trip stable, conservation du signe/extrêmes, écarts de distributions/quantiles et validité. Rejeter si queues excessivement tassées ou inverse instable. | Faible |
| E2 — flags binaires | SYN Flag Count, Fwd PSH Flags, PSH Flag Count, URG Flag Count. | Logits Bernoulli dédiés vs coordonnées continues. | Fréquences/modèles conditionnels par classe fit. | Sortie dure exactement 0/1; fréquences par classe, modalités rares, corrélation entre flags, gradients et GP. Rejeter si une classe/modalité s’effondre ou dépendance fortement dégradée. | Faible |
| E3 — entiers ordinaux/quantifiés | Entiers haute cardinalité, sous-ensemble sans `-1` candidat et sans `min_seg_size_forward`; ports et compteurs séparés. | Régression continue vs bins de quantiles fit-only + logits ordinaux/quantification compacte. | Bords et paramètres fit-only; monitor descriptif. | Intégralité native, support/modalités, quantiles, extrêmes, distances marginales et diversité. Rejeter si bins effacent trop les extrêmes/modalités. Ne pas lancer un softmax géant sans mesure de coût. | Modéré; élevé pour grand vocabulaire |
| E4 — zéro-inflation | Variables à ≥50 % zéro : sous-groupes Active/Idle, écarts-types IAT/packet et minima de longueurs; flags évalués à part. Down/Up Ratio (≈40,45 % zéro) en test secondaire. | Gate zéro/non-zéro et valeur conditionnelle signée; comparer à une seule tête continue. | Probabilité du gate et distribution conditionnelle fit-only; monitor descriptif. | Masse zéro et loi non-zéro par classe, signe/queues, corrélations. Rejeter si gate biaisé, gradients bloqués ou valeurs négatives perdues. | Modéré |
| E5 — triplets conjoints | Les huit groupes min/mean/max. | État d’égalité conjoint à quatre modalités, ancre signée et gaps avec point-masse nulle et composante positive seulement quand gap non nul. | États/gaps fit par classe; monitor descriptif. | Ordre construit; égalités/all-equal, marges et gaps par classe. Rejeter si états rares s’effondrent ou marges se déforment. Flow IAT conserve sa variante candidate `-1`. | Modéré |
| E6 — `-1` comme état candidat | Flow IAT Min, Init_Win_bytes_forward/backward; suivre séparément Fwd IAT Min sans le nommer sentinelle. | Indicateur exact de `-1` + distribution conditionnelle signée des autres valeurs; comparer au continu signé. Sens laissé inconnu. | Taux et support par classe fit; monitor ne calibre pas. | Reproduction du support/taux par classe, lois conditionnelles, corrélations et stabilité. Rejeter si les autres négatifs sont masqués, surapprentissage ou incohérence. | Faible à modéré |
| E7 — négatifs atypiques | Flow Duration, Flow IAT Min/Mean/Max, rates, Header Length Fwd/Bwd, `min_seg_size_forward`. | Transformation signée bijective; comparer éventuellement signe+magnitude sans seuil sémantique non validé. | Paramètres numériques fit-only; garder les observations intactes. | Signe, fréquences/classe, extrêmes, relations durée/rates, invalidités. Rejeter toute option qui efface ou « répare » implicitement des valeurs. | Faible à modéré |
| E8 — intégration hybride | 61 | Assembler uniquement les variantes acceptées via tronc conditionnel partagé, têtes spécialisées et critic global; GP mixte vs continu documenté. | Fit; monitor suivi seulement. | Toutes métriques communes, gradients/GP, comparaison appariée et répétée. Pas de choix final sans budget identique. | Élevé |

**Séquence :** E1–E7 restent isolées pour identifier leurs effets. E8 ne vient qu’après revue des ablations. Les modifications A/B/C, la calibration de pénalités, l’entraînement et l’évaluation finale sont hors de cette mission.

## 3. Critères à pré-enregistrer

Avant tout futur essai, figer dans une nouvelle configuration versionnée les seeds, lots/updates, paramètres de transformation, températures/relaxations, définition du GP, métriques et seuils. Pour qu’une représentation avance :

- le round-trip encode/décode doit être exact pour modalités discrètes et numériquement stable pour continues;
- aucune modalité connue ne doit disparaître sans décision documentée;
- égalités et fréquences conditionnelles des triplets sont comparées classe par classe;
- validité structurelle est rapportée par famille; contrôles empiriques et anomalies ne sont pas promus en règles dures pour convenance;
- distributions et extrêmes ne se dégradent pas au-delà d’une marge fixée avant l’essai;
- les gradients restent finis et actifs là où attendu, et l’apprentissage de chaque tête est vérifié;
- budgets identiques, seeds appariées et répétitions suffisantes pour écarter un effet dû au hasard.

Les marges de non-infériorité sont à établir avant l’expérience à partir de la variabilité bootstrap de `train_fit` stratifiée par classe et de la répétabilité de la référence. Aucune marge ad hoc n’est inventée ici.

## 4. Risques et contrôles

- **GP hors variété discrète :** interpolations de catégories peuvent être irréalisables; déclarer l’espace du GP et l’ablation correspondante.
- **Sortie dure non différentiable :** relaxations/ST biaisent les gradients; évaluer la sortie dure réellement décodée.
- **Perte des queues :** bins peuvent sous-représenter les extrêmes; suivre les quantiles 99/99,9, min et max sans écrêtage.
- **Modalités rares :** risque d’effondrement ou mémorisation; mesurer fréquence par classe, diversité et doublons.
- **Sens incertain :** `-1` reste candidat; négatifs durée/IAT/header conservés. Ne pas imposer une non-négativité universelle sans justification.
- **Effets confondus :** ne pas combiner représentation et renforcement rare de C avant les ablations séparées.
- **Ressources :** coûts qualitatifs seulement; benchmark machine séparé avant entraînement.
- **Monitor/test :** `train_monitor` est descriptif uniquement; aucun accès à `test.csv`. L’évaluation downstream reste une phase indépendante.

## 5. Priorités proposées

1. **E1 + vérification round-trip** : rapide, signé, conserve les valeurs atypiques et teste le conditionnement numérique.
2. **E2 flags binaires** : quatre variables à modalité certaine, faible coût.
3. **E5 triplets** : égalités fréquentes et structure observée; tester par groupe avant intégration.
4. **E4 zéro-inflation** : Active/Idle et écarts-types, en gardant le signe là où nécessaire.
5. **E3 entiers** : commencer sur petit sous-ensemble; éviter softmax pleine cardinalité et différer `min_seg_size_forward`.
6. **E6/E7** : tester `-1` comme modalité candidate et encoder les négatifs sans leur attribuer de sens.
7. **E8**, puis A/B/C séparément, après revue et nouvelle autorisation.

**Proposition :** conserver la représentation 61D actuelle en référence et ne pas la remplacer d’un seul coup. Évaluer des ablations petites, indépendantes et réversibles, puis assembler uniquement les gains reproductibles. Les gains et coûts sont des hypothèses; aucune expérience de ce plan n’a été exécutée.
