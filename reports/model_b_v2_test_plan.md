# CyberVision Gen — Plan de validation avant B v2

## Statut et interdictions

Plan uniquement. Aucun test n'a été ajouté ou exécuté; aucun entraînement, génération, modification de source ou checkpoint n'a eu lieu. Les tests futurs ne doivent lire que train.csv et fixtures artificielles, jamais test.csv.

## Préconditions

- Vérifier avant/après les hashes A0 = 4a10e992f7003bb829426bfd64f3ef6a09add3cbc98fcd45f626428e67851dd0 et B v1 = a7254c175c1f9bd8c5816236eafe9e9587dd82bcb8a5994fcbbdf63b2cad15a1.
- Profil 61 caractéristiques uniques: 33 entières, 28 continues, zéro booléen; les trois aliases sont absents du tenseur mais leur mapping est gardé.
- Le scaler 61D est ajusté sur train fit seulement; l'ordre feature/scaler est identique dans générateur, pénalités et validateur.
- Définir seeds, device, tolérances et chemins versionnés avant smoke test.

## Fixtures avec résultats attendus

| ID | Fixture artificielle | Résultat attendu |
|---|---|---|
| INT-01 | Entiers 0, 3, −1 | Pénalité périodique nulle; −1 valide en tant qu'entier. |
| INT-02 | n+0.25, n+0.5, n+0.75 | Pénalité positive; gradient non nul au quart/trois-quarts; gradient nul attendu aux entiers et demi-entiers. |
| INT-03 | Même fraction avec scaler s=1, 10^3, 10^8 | Gradient envers z fini, borné par la formule; pas d'amplification proportionnelle à s. |
| INT-04 | Batch 33 entiers et 28 continues | Les continus ne contribuent pas à la famille intégralité. |
| INT-05 | Périodique vs distance/Huber aux entiers, quart, demi, ties ±epsilon | Valeurs/gradients conformes; cuspides documentées; aucune assertion non-nulle aux stationnaires. |
| UNIT-01 | x connu, z=(x−mu)/scale puis z*scale+mu | Retour à x dans tolérance documentée. |
| UNIT-02 | Paramètres et données connus | Une seule inversion restitue x; seconde inversion échoue. Aucune transformation inconnue. |
| PORT-01 | Ports 0, 65535, −1, 65536 | 0 et 65535 valides; deux autres bornes violées. |
| SENT-01 | Init Window −1, 0, 65535, −2, 65536 | −1 masque seulement son nonnegative/bounds; plages endpoints acceptées, hors plage rejetées. |
| SENT-02 | Flow IAT Min=−1, Mean=0, Max=10 | Sentinel compté; nonnegative/lower-order masqués; upper-order et règles indépendantes actives. |
| SENT-03 | Flow IAT Min=−1, Mean=11, Max=10 | Mean≤Max reste violée malgré sentinel. |
| ORD-01 | Triple min≤mean≤max et chaque inversion | Cas ordonné valide; inversion basse ou haute signalée par sa règle. |
| COUNT-01 | Fwd PSH=2/Fwd packets=2 puis Fwd PSH=3 | Premier valide, deuxième dépassement; vérifier aussi flags globaux vs Fwd+Bwd. |
| ALIAS-01 | Les trois paires alias/canonique | Sortie a seulement les canoniques; mapping disponible; aucune perte alias dans la doc. |
| SUB-01 | Subflow Fwd Packets=2 et total=8 | Égalité non imposée; monitor signalé sans invalidité. |
| DOWNUP-01 | Ratio 0, 1, 156 puis 1.5 | Trois premières entières; 1.5 rejeté selon profil source versionné. |

## Gradients et réseau

- Générateur accepte bruit/labels et retourne [batch,61]; critic retourne [batch]; labels sont dans l'intervalle des classes.
- Chaque famille: loss, poids, gradients z et paramètres G finis; calcul autograd sans optimizer step.
- Tester gradient non nul seulement à un point non stationnaire connu, comme un quart entier. Les gradients aux entiers/demi-entiers sont attendus nuls pour la périodique.
- Weight zéro coupe uniquement cette famille; normalisateurs constants ne sont pas entraînables.
- Vérifier ratios à l'adversarial, cosinus, NaN/Inf, petites/grandes scales, constante, r_floor actif et gros x converti float64.

## Sentinelles et cohérence unités/validateur

- Une ligne Flow IAT Min=-1 avec une violation indépendante (port hors plage ou ordre d'une autre feature) doit rester invalide.
- Le sentinel ne masque que ses deux termes incompatibles; pas de masque complet de ligne.
- Init Window sentinel masque seulement nonnegative/bounds de sa cellule; integer reste actif.
- Comparer les règles, masks et monitors du validateur aux fixtures. L'inverse scaler s'applique exactement une fois; sortie validateur en unités natives.
- Rapporter fréquence sentinel par classe; référence train actuelle 2 308. Aucune substitution ou suppression.

## Monitor train-only et futur smoke test

Fixer un monitor stratifié par classe provenant du train, exclu des updates et du fit du nouveau scaler; noter la sélection, seed et effectifs. Séparer ses taux de violation par classe de ceux du dernier batch de génération. Aucune ligne test.
Le smoke test futur peut faire une passe avant/arrière et un batch minuscule train-only. Il n'a pas été lancé dans cette phase et ne doit pas écraser A0/B.

## Critères avant entraînement

1. Schéma v2 et profil 61D valides; unités, types, aliases et règles documentés.
2. Fixtures donnent tous les résultats attendus; aucun sentinel transformé.
3. Aucun double inverse scaling et aucun accès test.
4. Gradients finis et ratios documentés; toute alerte configurable exige correction ou justification.
5. Hashes A0/B inchangés; tous chemins v2 distincts.
6. Config, seeds, monitor train et critères d'arrêt sont enregistrés.

L'évaluation finale sur test réel indépendant vient uniquement après entraînement et sélection sans fuite.
