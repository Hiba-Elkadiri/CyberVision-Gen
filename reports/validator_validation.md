# Validation du validateur de plausibilité — phase 1

## Portée

Validateur corrigé et vérifié sur des exemples artificiels, un échantillon du train réel et les sorties A0. Les contrôles portent sur les unités CICFlowMeter d'origine. Aucun entraînement n'a été lancé et le test tenu à l'écart n'a pas été lu.

## Résultats

| Jeu contrôlé | Lignes | Lignes invalides | Taux | Sentinelles non résolues |
|---|---:|---:|---:|---:|
| artificiel_valide | 1 | 0 | 0.00% | 0 |
| artificiel_invalide | 5 | 5 | 100.00% | 0 |
| train_reel_echantillon | 11456 | 0 | 0.00% | 5 |
| A0_synthetique | 1200 | 1200 | 100.00% | 0 |

Le scénario artificiel valide passe et chaque scénario artificiel invalide est détecté. Dans l'échantillon réel, le nombre de violations de règles dures agrégé sur les règles/features est **0** ; cette somme compte une même ligne plusieurs fois si plusieurs règles la concernent. Les occurrences `Flow IAT Min=-1` sont signalées séparément (5) et ne sont ni réparées ni comptées comme violation avant investigation.

## Choix de définition

- Les champs PSH/URG retenus sont des comptes d'occurrences selon la documentation CICFlowMeter ; ils ne sont pas traités comme booléens.
- `Destination Port` est borné à `[0, 65535]`. Les champs Init_Win acceptent le sentinelle documenté `-1` ou une valeur de `[0, 65535]`.
- Intégralité et ordre min ≤ moyenne ≤ max utilisent une tolérance numérique (`1e-6` absolu + `1e-9` relatif).
- Cinq relations exactes confirmées sur les 1 765 599 lignes préparées du train sont des contraintes dures. Les deux relations de sous-flux en octets restent des moniteurs empiriques et ne sont pas imposées.

Le détail par règle et classe est dans `results/tables/validator_audit.csv`. Le sentinelle `Flow IAT Min=-1` fera l'objet de la phase d'investigation distincte.
