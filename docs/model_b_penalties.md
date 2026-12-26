# Modèle B — définition des pénalités de plausibilité

## Domaine et normalisation

Le générateur produit `z` dans l'espace standardisé A0. Les pénalités sont calculées sur les unités d'origine, sans réajuster le scaler :

\[
x_i = z_i\,s_i^{train}+\mu_i^{train}.
\]

Les constantes du scaler sont chargées depuis `preprocessing_parameters.json`, stockées comme constantes du modèle et appliquées une seule fois. La conversion `z → float64 → x` conserve le gradient vers `z`. Pour chaque variable, définir sur le train uniquement une échelle robuste

\[
q_i=\max(\mathrm{IQR}_{train}(x_i),\,\alpha\,\mathrm{Std}_{train}(x_i),\,\epsilon_i),
\]

où `α=1.0` est le plancher candidat configurable contre les IQR presque nuls (variables à forte masse en zéro), et `ε_i=1e-12`. Si IQR et écart-type sont tous deux nuls, repli à 1 dans l'unité d'origine. Pour une relation, utiliser `q_r=max(q_i)` parmi les variables qui la composent. Les pénalités sont moyennées par contrainte puis par famille, afin que les familles ayant plus de variables ne pèsent pas automatiquement davantage. Ce plancher doit être réexaminé à partir des losses observées lors du smoke test et, ensuite seulement, d'un petit pilote d'entraînement.

On peut utiliser le hinge lisse à seuil nul

\[
\rho_\tau(u)=\max\{\tau\,\mathrm{softplus}(u/\tau)-\tau\log 2,\,0\}^2,
\]

qui est nul dans le domaine satisfait et croît quand la violation augmente. `τ` est exprimé en unités normalisées et doit être fixé/configuré avant l'expérience.

## Formules proposées

### Non-négativité

Pour l'ensemble `N` des variables non négatives, hors sentinelles autorisées :

\[
L_{neg}=\frac{1}{|N|}\sum_{i\in N}\mathbb{E}\left[\rho_\tau\left(-x_i/q_i\right)\right].
\]

La sentinelle documentée `-1` des deux champs Init_Win est masquée. Pour `Flow IAT Min`, le masque vaut zéro si la sortie est dans la tolérance du sentinelle `-1`; la fréquence est aussi enregistrée. La pénalité n'établit pas la signification de cette valeur.

### Intégralité

Pour les compteurs et les variables que le validateur définit comme entières, employer une pénalité périodique différentiable :

\[
L_{int}=\frac{1}{|I|}\sum_{i\in I}\mathbb{E}\left[\sin^2(\pi x_i)\right].
\]

Elle est nulle aux entiers et positive aux fractions. Calculer la phase sur la partie fractionnaire en float64 pour réduire les erreurs des grandes valeurs. Elle ne garantit pas une valeur entière après sérialisation; la validation finale reste obligatoire. La pénalité a des points stationnaires aux demi-entiers et doit être surveillée.

### Bornes

Pour un intervalle `[l_i,u_i]` :

\[
L_{bound}=\frac{1}{|B|}\sum_{i\in B}\mathbb{E}\left[
\rho_\tau((l_i-x_i)/q_i)+\rho_\tau((x_i-u_i)/q_i)\right].
\]

Dans v1, cela couvre `Destination Port ∈ [0,65535]` et `Init_Win_bytes_{forward,backward} ∈ {-1} ∪ [0,65535]`, avec masque autour de la sentinelle autorisée. Une pénalité souple peut laisser une petite violation résiduelle; elle ne remplace pas un validateur.

### Ordre min ≤ moyenne ≤ max

Pour chaque triplet `(a,m,b)` du schéma :

\[
L_{ord}=\frac{1}{|R|}\sum_{(a,m,b)\in R}\mathbb{E}\left[
\rho_\tau((a-m)/q_r)+\rho_\tau((m-b)/q_r)\right].
\]

Le triplet Flow IAT est masqué lorsque `Flow IAT Min` vaut le sentinelle non résolu. Les triplets sont inclus seulement quand les trois colonnes sont présentes.

### Égalités déterministes

Pour les cinq paires confirmées sur les 1 765 599 lignes du train préparé :

\[
L_{eq}=\frac{1}{|E|}\sum_{(i,j)\in E}\mathbb{E}\left[((x_i-x_j)/q_{ij})^2\right].
\]

Cette forme est différentiable et pousse les paires vers l'égalité. `q_ij=max(q_i,q_j)` évite que l'unité ou l'amplitude d'une paire domine les autres. Vérifier que chaque égalité reste valide après l'inversion du scaler et l'écriture CSV.

## Perte du générateur

\[
L_G=-\mathbb{E}[D(G(z,c),c)] + \lambda_{neg}L_{neg}+\lambda_{int}L_{int}
+\lambda_{bound}L_{bound}+\lambda_{ord}L_{ord}+\lambda_{eq}L_{eq}.
\]

Le critic conserve la perte Wasserstein-GP A0, y compris son gradient penalty, sans pénalité de plausibilité ajoutée. Chaque `λ` est indépendant et activable/désactivable dans `configs/model_b_experiment.yaml`. Les valeurs initiales de poids du fichier sont **provisoires**; une courte étude de sensibilité est à valider avant l'entraînement complet.

## Hors pénalité dans v1

- Les champs PSH/URG/SYN restent des comptes, non des booléens. `count ≤ paquets` est un hard check et peut devenir une pénalité dédiée après validation de la formule et des cas observés.
- Les deux relations de sous-flux en octets sont des moniteurs empiriques, jamais des égalités forcées dans v1.
- Les contraintes discrètes couplées (par exemple port entier et borné simultanément) sont mesurées séparément. Les penalties sont des objectifs souples, pas une projection ou un post-traitement.
- Non-finités, taux de sentinelles, taux de violations par règle, doublons et métriques de qualité sont des moniteurs d'évaluation; aucune ligne synthétique n'est supprimée ni réparée automatiquement.

## Limites et vérifications

La pénalité périodique peut avoir des points stationnaires et ne modélise pas la distribution empirique des entiers. Le hinge souple dépend de `τ`. La somme des contraintes peut entrer en conflit avec l'objectif Wasserstein et réduire diversité/fidélité. Les poids doivent être comparés par ablation, avec pertes par famille enregistrées et validation A0/B identique.
