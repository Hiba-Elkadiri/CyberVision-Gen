# Benchmark CPU et pilote A/B/C en 61D — 19 décembre 2026

## Conclusion

Le microbenchmark et un pilote très réduit pour A, B v2.2 et C ont été exécutés. Les trois optimisations ont terminé sans NaN/Inf signalé et ont écrit des checkpoints expérimentaux en 61D. **Aucun des trois modèles n'est prêt pour l'évaluation scientifique : 240/240 lignes générées au monitor sont invalides à chacune des trois époques.** Les variations de loss sur 15 mises à jour du générateur par modèle ne démontrent ni convergence ni utilité de classification.

Le test n'a pas été lu et aucune évaluation finale n'a été lancée. Les checkpoints A0 et B v1 sont inchangés. Aucun dataset synthétique n'a été exporté.

## Audit matériel

| Mesure | Audit avant benchmark | Benchmark | Après pilote |
|---|---:|---:|---:|
| RAM totale | 15,69 Go | — | 15,69 Go |
| RAM disponible | 1,45 Go | 1,107 Go au départ; minimum 1,004 Go; 1,003 Go à la fin | 0,964 Go |
| Utilisation RAM | 90,7 % | — | 93,9 % |
| RSS processus benchmark | — | 0,271 Go avant modèles; pic 0,371 Go; 0,354 Go après | — |
| CPU | 8 cœurs logiques | 2 threads PyTorch pour le benchmark | 8 cœurs logiques |
| Python / PyTorch | Python 3.13.2 / PyTorch 2.10.0+cpu | idem | idem |
| CUDA locale | indisponible | indisponible | indisponible |
| Espace disque libre | 34,76 Go | — | 36,46 Go |

Aucun environnement GPU externe n'est connecté à cette session; la disponibilité d'un compte cloud ne peut pas être vérifiée depuis ce workspace. Colab indique que le matériel, les limites et l'accès GPU varient et ne sont pas garantis ([FAQ officielle Colab](https://research.google.com/colaboratory/faq.html)). Kaggle permet de choisir un accélérateur dans les paramètres du notebook, avec quota GPU et disponibilité soumis à capacité ([documentation Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage)). Pour un entraînement complet, préférer une machine GPU avec stockage persistant et durée garantie; Colab/Kaggle conviennent pour une première exécution transférée, à condition de vérifier quota et capacité avant le lancement.

## Microbenchmark contrôlé

Configuration : [model_abc_61d_cpu_benchmark.yaml](../configs/model_abc_61d_cpu_benchmark.yaml). Le script a lu les 50 000 premières lignes de `train_fit.csv` uniquement (1,24 s de lecture), sélectionné un lot stratifié de 32 observations (16 BENIGN, 16 DDoS), et exécuté une mise en chauffe puis trois mises à jour mesurées de chaque composant et de chaque variante. Cela représente 24 pas d'optimiseur au total, sans checkpoint ni export synthétique. `train_monitor.csv` et `test.csv` n'ont pas été ouverts.

| Modèle | Critique moyen / pas | Générateur moyen / pas | Paire critique + générateur | Forme générée | Gradients finis |
|---|---:|---:|---:|---:|---|
| A61 | 0,0115 s | 0,0062 s | 0,0177 s | 32 × 61 | oui |
| B v2.2 | 0,0070 s | 0,0357 s | 0,0427 s | 32 × 61 | oui |
| C61 | 0,0189 s | 0,0136 s | 0,0325 s | 32 × 61 | oui |

Les durées proviennent de trois pas après chauffe et restent des estimations bruyantes, sur batch 32 et deux classes seulement. Elles ne se transposent pas directement à une configuration complète avec batch 128, cinq mises à jour du critique et douze classes. Le lot ne permet pas de juger l'apprentissage des classes rares. Le JSON détaillé se trouve dans [model_abc_61d_cpu_benchmark_v2.json](../results/tables/model_abc_61d_cpu_benchmark_v2.json).

Le générateur B immédiatement après le microbenchmark a produit 32 lignes de 61 variables; le validateur strict les a toutes rejetées. C'est cohérent avec un générateur fraîchement initialisé et quelques pas, et ne constitue pas une mesure de modèle entraîné.

## Pilote expérimental

Configuration A/B initiale : [model_abc_61d_cpu_pilot_proposed.yaml](../configs/model_abc_61d_cpu_pilot_proposed.yaml). Configuration C corrigée : [model_abc_61d_cpu_pilot_v2_proposed.yaml](../configs/model_abc_61d_cpu_pilot_v2_proposed.yaml).

Le pilote utilise `train_fit` seulement pour les mises à jour, réservoir plafonné à 256 lignes/classe, 12 classes, batch 32, 3 époques, 5 lots/époque et 1 mise à jour du critique par générateur. Chaque modèle a donc réalisé 15 mises à jour du critique et 15 du générateur. Le monitor est utilisé uniquement pour le contrôle, à raison de 20 lignes/classe (240 lignes par époque); il n'alimente aucun optimiseur.

| Modèle | Loss générateur, époque 1 → 3 | Loss critique, époque 1 → 3 | Invalides monitor, chaque époque | Statut |
|---|---|---|---:|---|
| A61 | -0,0075 → -0,0554 → -0,1529 | 9,1958 → 8,8710 → 8,4422 | 240/240 (100 %) | pas de NaN/Inf signalé; checkpoint pilote |
| B v2.2 | 0,0375 → -0,0147 → -0,0974 | 9,1902 → 8,8619 → 8,4232 | 240/240 (100 %) | pas de NaN/Inf signalé; checkpoint pilote |
| C61 corrigé | -0,0085 → -0,0527 → -0,1455 | 9,2264 → 8,8956 → 8,4995 | 240/240 (100 %) | pas de NaN/Inf signalé; checkpoint pilote |

Pour B, les pertes non pondérées à la dernière époque sont : non-négativité 0,00917; intégralité 0,08534; bornes 0,000113; ordre min/moyenne/max 0,01009; moniteurs compteurs 0. La violation reste dominée par de nombreuses valeurs négatives, non entières et des ordres min/moyenne/max incorrects. L'intégralité touche notamment presque toutes les lignes pour plusieurs features. Les quatre relations de compteurs demeurent des audits seulement.

### Correction de C pendant le pilote

Le premier essai C v1 est conservé, mais exclu de toute comparaison : le code utilisait les effectifs du réservoir plafonné (256 par classe), rendant les probabilités identiques à A. Le calcul a été corrigé pour utiliser les effectifs complets de `train_fit` dans les métadonnées préparées; le checkpoint C v2 enregistre cette provenance. Ses probabilités de classe vont de 0,00418 à 0,23750. A et B ne sont pas affectés par cette correction.

## Checkpoints et historiques

| Variante | Checkpoint | Historique |
|---|---|---|
| A61 | `models/pilots/model_a_61d_cpu_pilot_v1_epoch_003.pt` | `results/tables/pilot_a61_cpu_v1_history.json` |
| B v2.2 | `models/pilots/model_b_v2_2_61d_cpu_pilot_v1_epoch_003.pt` | `results/tables/pilot_bv2_2_cpu_v1_history.json` |
| C61, essai à exclure | `models/pilots/model_c_61d_cpu_pilot_v1_epoch_003.pt` | `results/tables/pilot_c61_cpu_v1_history.json` |
| C61, sampling corrigé | `models/pilots/model_c_61d_cpu_pilot_v2_epoch_003.pt` | `results/tables/model_c_61d_cpu_pilot_v2_history.json` |

Les trois checkpoints retenus ont 61 features, 12 labels et 30 pas d'optimiseur chacun (15 pas critique + 15 pas générateur). Ils sont des checkpoints de pilote, jamais des modèles convergés. A0/B v1 ont été vérifiés par empreinte SHA-256 après le pilote et correspondent toujours aux empreintes du préflight.

## Estimation indicative du protocole complet

La proposition complète contient 2 000 cycles générateur par modèle (40 époques × 50 lots) et cinq mises à jour du critique par cycle. Une extrapolation linéaire du benchmark batch 32 vers batch 128 donne environ **9,5 min pour A61, 10 min pour B v2.2 et 15,5 min pour C61**, avant les probes/validations d'époque, les scans de fichiers complets et les ralentissements concurrents. C'est une estimation basse et très incertaine, non une promesse de durée. La mesure avec trois pas seulement n'est pas suffisante pour planifier un créneau complet.

La contrainte dominante reste la marge mémoire : environ 0,96 Go étaient disponibles après le pilote, tandis que le réservoir proposé à 50 000 lignes pour chacune de 12 classes contient jusqu'à environ 293 Mo de matrices float64, sans compter les chunks CSV, les copies temporaires, PyTorch et le système. Je recommande de ne pas lancer la configuration complète sur ce poste tant que la RAM disponible n'a pas été libérée ou augmentée.

Une configuration GPU de transfert est préparée et désactivée : [model_abc_61d_training_gpu_proposed.yaml](../configs/model_abc_61d_training_gpu_proposed.yaml). Elle garde les mêmes features, partitions, seeds et protocole; seul le device vise CUDA. Le trainer échoue maintenant explicitement si CUDA est demandé mais indisponible, au lieu de basculer silencieusement sur CPU. Sur Colab/Kaggle, il faudra copier les données train préparées et le dépôt, vérifier CUDA et l'espace persistant, puis activer séparément la configuration après validation.

## Tests, limites et suite

- Compilation Python du benchmark et du trainer : réussie.
- Suite de régression du validateur et des pénalités : 27/27 tests réussis avant le pilote; les changements postérieurs portent sur le trainer et son sampling C.
- Vérifications du pilote : checkpoints lisibles, shapes 61D, classes 12, losses et gradients finis; le monitor strict échoue à 100 % pour A, B et C.
- Aucun entraînement complet, génération de dataset, entraînement de classifieur, évaluation test, sélection d'hyperparamètres ni réparation automatique n'a été fait.

La RAM disponible est descendue à 0,964 Go et l'utilisation système a atteint 93,9 %. Ne pas lancer les 30 000 pas prévus sur cette machine. Le pilote confirme que les petites mises à jour passent, mais pas que le parcours de données complet et l'entraînement long seront assez fiables ici. Le prochain travail utile est d'améliorer la plausibilité (notamment intégralité/positivité/relations), puis d'exécuter les expériences sur un GPU avec assez de RAM et un stockage persistant. Tout transfert doit conserver les fichiers versionnés, les seeds, le scaler train-only et la séparation stricte du test.

**Contrat d'accès observé :** `train_fit` lu; `train_monitor` utilisé uniquement pour monitoring/génération de validation; `test.csv` non lu; aucun résultat final; aucun résultat de pilote présenté comme résultat scientifique.
