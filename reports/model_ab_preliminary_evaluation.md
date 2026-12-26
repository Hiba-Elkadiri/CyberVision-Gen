# Modèle B — entraînement et évaluation préliminaire

## Protocole et intégrité

B a été entraîné pendant 40 époques à partir des seules données `data/processed/train.csv`, avec les 12 classes, un plafond de 5 000 lignes par classe, la graine 42 et les paramètres d'optimisation A0. Les pénalités initiales étaient toutes pondérées à 1, avec `τ=0.1` et plancher d'échelle `α=1.0`. Le test n'a pas été lu. L'évaluation A0/B utilise 100 générations par classe et le même échantillon train de référence par classe; le validateur corrigé est appliqué aux deux.

Le checkpoint A0 a été conservé. SHA-256 après l'expérience : `4a10e992f7003bb829426bfd64f3ef6a09add3cbc98fcd45f626428e67851dd0`.

Le train préparé conserve 2308 occurrences de `Flow IAT Min = -1`. Aucun des 1 200 échantillons synthétiques A0 ou B n'a cette sentinelle; cela ne résout pas son statut dans les données réelles.

## Résumé quantitatif

| Modèle | KS marginale moyenne (classe × variable) | Écart Frobenius corrélation normalisé | Lignes invalides | Taux invalide | Doublons exacts avec train | Doublons synthétiques internes |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 0.498851 | 1.443165 | 1200/1 200 | 100% | 0% | 0% |
| B | 0.751257 | 2.382543 | 1200/1 200 | 100% | 0% | 0% |

Une KS et un écart de corrélation plus faibles sont préférables. Sur cette exécution, B est moins proche du train qu'A0 sur ces deux métriques et ne réduit pas le taux de lignes invalides. Aucune classe n'a un taux de lignes invalides inférieur à 100 % dans A0 ou B :

| Classe | A0 invalide | B invalide |
|---|---:|---:|
| BENIGN | 100% | 100% |
| Bot | 100% | 100% |
| DDoS | 100% | 100% |
| DoS GoldenEye | 100% | 100% |
| DoS Hulk | 100% | 100% |
| DoS Slowhttptest | 100% | 100% |
| DoS slowloris | 100% | 100% |
| FTP-Patator | 100% | 100% |
| PortScan | 100% | 100% |
| SSH-Patator | 100% | 100% |
| Web Attack � Brute Force | 100% | 100% |
| Web Attack � XSS | 100% | 100% |

## Violations détaillées

Les occurrences ci-dessous sont des **hits de règles non exclusifs**; une ligne peut enfreindre plusieurs règles. Le contrôle `count ≤ paquets` reste un audit et n'est pas dans la loss de B.

| Famille | A0 | B | Écart B − A0 |
|---|---:|---:|---:|
| bornes | 1078 | 238 | -840 |
| comptes ≤ paquets (audit) | 3316 | 960 | -2356 |
| intégralité | 34656 | 40463 | +5807 |
| ordre min ≤ moyenne ≤ max | 4969 | 4620 | -349 |
| valeurs non finies | 0 | 0 | +0 |
| valeurs négatives | 28090 | 15173 | -12917 |
| égalités déterministes | 6000 | 6000 | +0 |

La famille des égalités déterministes reste à 6 000 violations pour les cinq relations (1 200 par relation) dans chacun des modèles. Les pénalités ne sont donc pas encore suffisantes pour satisfaire exactement ces égalités. Les hits d'intégralité augmentent dans B malgré la pénalité périodique. Les violations négatives, de bornes et `count ≤ paquets` diminuent, mais sans faire passer une ligne synthétique sous le seuil d'invalidité.

## Journal B et interprétation

À l'époque 40 : loss adversariale G = 0.2492; loss totale G = 77.4993; loss critic = -8.9328; gradient penalty = 0.1855. Les cinq losses de pénalité et les taux d'audit sont dans `model_b_training_history.csv`. Le mini-lot de suivi final restait à 100% de lignes invalides.

Cette expérience vérifie que l'implémentation s'entraîne et produit des journaux, mais elle **ne valide pas encore l'efficacité de B**. L'écart entre pertes et le maintien des égalités exactes suggèrent de revoir la mise à l'échelle/pondération et l'imposition structurelle de variables dupliquées avant C. Une étude de sensibilité complète des poids n'a pas été réalisée : seul le candidat `1.0` par famille a été entraîné. Ces constats ne sont pas des preuves de cause; ils motivent le diagnostic suivant.

## Limites et sécurité des données

Les doublons exacts avec train sont à 0 % pour les deux générations; ce contrôle ne détecte pas les quasi-doublons ni les chevauchements de sessions. Le rapport de préparation indique que l'ordre temporel et la séparation de sessions n'ont pas pu être vérifiés, faute d'horodatages/provenance conservée. Le jeu de test n'a servi ni à l'entraînement, ni à la génération, ni à cette évaluation préliminaire.

## Conclusion de phase

Ne pas commencer C sur la base de cette exécution. Il faut d'abord diagnostiquer et améliorer B, puis refaire la comparaison A0/B avec le même validateur. Le code et les artefacts ici sont conservés comme première expérience B, pas comme modèle validé.
