# Audit post-exécution — smoke A v5

## Périmètre

Lecture seule. Inspection du checkpoint, de l'historique, de la configuration et du code runner; reconstruction en mémoire de l'initialisation avec seed pour comparer les poids. Aucun entraînement, génération, dataset, `train_monitor` ou `test.csv` lu durant cet audit.

## Checkpoint et exécution

- Chemin : `models/experiments/hybrid_v5_a_smoke/a_hybrid_v5_smoke.pt`.
- Taille : 347 767 octets. SHA-256 : `deb25c145f8f3dc0e276910333d9dee4874f5312289737e3a71652dcdeaed4d6`.
- `torch.load(..., weights_only=True)` réussit. Contenu vérifié : modèle A_v5, état generator/critic, 61 noms de features, 12 labels, metadata E1 (57 noms et échelles), 33 features entières, config, historique et indicateurs `from_scratch=true`, `training_source=train_fit only`, `test_csv_read=false`, `train_monitor_used=false`.
- La configuration enregistrée correspond à `configs/model_hybrid_v5_smoke.yaml` : CPU, 1 thread, batch 8, seed 95119, latent 64, embedding 32, hidden 128, 40 updates générateur, 1 critic update/update générateur, Adam 1e-4, lambda GP 10, réservoir train_fit plafonné à 256 par classe et échantillon échelle 50 000.
- Historique `results/tables/hybrid_v5_a_smoke_history.json` : 40 updates exactement, numérotées séquentiellement de 1 à 40; chaque entrée inclut critic loss, terme Wasserstein, GP, generator loss, norme gradient G et RAM libre. Les 40 valeurs de chaque série sont finies.
- RAM enregistrée : 2,215 Gio au départ du chronomètre d'entraînement; intervalle observé pendant les updates 2,147–2,150 Gio; après run 2,148 Gio.

## Évolution des métriques

| Série | Update 1 | Update 40 | Min | Max | Fini |
|---|---:|---:|---:|---:|---|
| Critic loss (Wasserstein + 10×GP) | 8,6999 | 2,6725 | 2,6725 | 8,6999 | Oui |
| Terme Wasserstein | -0,3971 | -4,8919 | -4,8919 | -0,3971 | Oui |
| Gradient penalty | 0,9097 | 0,7564 | 0,7564 | 0,9097 | Oui |
| Generator loss | -0,0111 | -0,2956 | -0,2956 | -0,0111 | Oui |
| Norme L2 gradient G | 0,2747 | 1,0215 | 0,2412 | 1,0215 | Oui |

La tendance sur 40 pas n'est pas une preuve de convergence ni de fidélité de distribution.

## Vérification des updates et protection des références

En recréant les modèles initiaux avec seed 95119, l'écart max est 0,0054083 pour G et 0,0053480 pour C. Tous les 31 tenseurs d'état du générateur ont changé. Huit tenseurs critic sur neuf ont changé; seul `network.6.bias` est strictement inchangé, cohérent avec le biais scalaire final qui s'annule dans la différence des scores Wasserstein.

Les hashes consignés au run concordent avec les fichiers actuels :

- v3 A : `dd3a1a4ed70dbfd17f2204f55053d23d9e9f82f99f18e35175f9587e0e6e48de` — identique.
- v4 A : `8aa2fabd3006f155474671361c2391e9ac86616e5b57717fe90e88ff11c6fb28` — identique.

La provenance train_fit est étayée par la config enregistrée, les champs de provenance du checkpoint et le runner inspecté : l'unique chemin CSV utilisé est `fit_data=data/processed/model_b_v2/train_fit.csv`, lu par chunks. Cela constitue une preuve du protocole déclaré et du code exécuté, pas une trace système indépendante d'ouverture de fichier.

## Durée et exploitabilité

La durée de 1,016 s dans l'historique est plausible pour 40 petits updates MLP CPU de batch 8, mais **ce n'est pas le temps complet du processus** : le timer `perf_counter` commence après le scan train_fit, l'ajustement E1, la construction des réservoirs, l'initialisation des modèles et des optimizers. La durée totale de préparation n'est pas enregistrée; l'annonce « run entier en ~1 s » est donc inexacte.

Le checkpoint est structurellement exploitable : il se charge, contient les poids appris, la liste ordonnée de features/classes, les échelles E1 et les paramètres v5 permettant d'instancier le générateur. Il n'existe cependant pas encore de commande de génération v5 dédiée vérifiée dans cette mission et aucun échantillon n'a été évalué. La qualité reste inconnue.

## Décision

**GO pour une génération diagnostique limitée et une validation v2.2**, sans réentraînement, sous réserve d'écrire les sorties dans un nouveau dossier et de conserver les CSV bruts. Le smoke confirme l'exécution technique et des mises à jour effectives, pas la plausibilité statistique. Aucune conclusion de convergence scientifique ou de bénéfice applicatif n'est permise.
