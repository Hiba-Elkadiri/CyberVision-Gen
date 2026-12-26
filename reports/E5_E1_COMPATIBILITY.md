# Compatibilité technique E5 / E1

## Ordre mathématique recommandé

L'encodage E5 se fait en unités natives : ancre `a=min`, écarts `d1=mean-min`, `d2=max-mean`, et état conjoint `s∈{0,1,2,3}` indiquant quels écarts sont non nuls à tolérance absolue `1e-6`. Le décodeur applique l'état aux écarts non négatifs puis reconstruit `a`, `a+d1`, `a+d1+d2`. L'ancre peut rester négative.

E1 s'applique **après** la reconstruction native aux trois coordonnées destinées au critic. Pour décoder, le générateur inverse E1 sur l'ancre, construit les deux écarts natifs et les trois valeurs ordonnées, puis applique E1 pour présenter les features au critic. Comme E1 est strictement croissante, l'ordre est conservé en arithmétique exacte. La tolérance de round-trip est numérique; l'état E5, et donc les égalités, est décodé exactement avant E1.

Les prototypes existants fournissent déjà `TripletCodec` (états, tolérance, encode/decode) et `differentiable_from_logits` (softmax + straight-through argmax, softplus pour les écarts). Le gradient est un estimateur biaisé à travers la sélection discrète; gradients finis ne prouvent pas la bonne calibration des états.

## Entiers

La quantification STE de v4 est monotone si elle est appliquée à chaque composante native ordonnée avec le même arrondi : `x<=y` implique `round(x)<=round(y)`. Ainsi, quantifier les coordonnées entières d'un triplet après le décodage E5 ne réintroduit pas l'inversion d'ordre; les égalités exactes restent égales. Le modèle réel CIC a des triplets mixtes (par ex. min/max entiers et moyenne continue), donc seuls les champs listés entiers dans les métadonnées doivent être quantifiés. La tolérance 1e-6 sert à encoder les égalités, pas à arrondir les valeurs natives.

## Vérifications exécutées

Tests synthétiques ajoutés : composition E5/E1 en float64, ancre négative, quatre états, égalités, ordre avec tolérance numérique, gradients finis et quantification entière STE monotone. Ils utilisent de petits tenseurs et n'entraînent aucun modèle. Les prototypes E5 n'ont pas été modifiés. Les fréquences train_fit pour chaque état et chaque classe sont dans `results/tables/e5_state_frequencies_train_fit_by_class.csv` (lecture en chunks, tolérance native 1e-6).

Flow IAT est explicitement hors `TRIPLETS` et reste hors E5. E5 ne corrige ni la non-négativité, ni les moniteurs de totaux, ni les sentinelles, ni les valeurs hors support marginal. Une architecture doit aussi éviter que les têtes indépendantes originales écrasent les triplets décodés; il faut retirer les 21 dimensions triplet de la tête libre et ajouter, par groupe, une ancre, quatre logits d'état et deux paramètres d'écart.

## Gradient penalty

Le gradient penalty WGAN-GP existant interpole en ligne droite dans l'espace 61D E1/E2, et produit donc pour les bits et les variables discrètes des points hors support. Le garder assure la comparabilité avec v4, mais n'en établit pas l'adéquation théorique à l'espace hybride. Pour une future v5, le comparer sur un micro-benchmark séparé : GP standard en espace observé encodé, et GP calculé seulement sur les coordonnées continues tout en gardant la condition/variables discrètes fixes. Ne sélectionner aucune option sur la seule baisse de loss; comparer stabilité des gradients et validité native.
