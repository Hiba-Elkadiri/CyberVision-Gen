# Audit de finalisation — 19 décembre 2026

## Résumé

**Le projet n'est pas finalisé scientifiquement à ce stade.** Le prétraitement, le baseline historique, le modèle A 64D et les expériences historiques B 64D existent. B v2.5 possède une calibration sans optimisation. Le schéma B v2.2 est maintenant relié au validateur et aux pénalités, avec un préflight 61D réussi. En revanche, aucun checkpoint A/B/C comparable en 61D n'a été entraîné; C n'existe pas encore comme artefact entraîné. Les résultats de classification disponibles proviennent du pipeline historique 64D et ne répondent pas à la comparaison finale commune en 61D.

## État vérifié

- Données préparées : CIC-IDS2017, 1 765 599 lignes train d'origine, 756 695 test; partitions train_fit (1 589 039 lignes) et train_monitor (176 560 lignes environ) pour B v2, avec scaler ajusté sur fit uniquement.
- Espace de features : les anciens modèles A/B et le baseline RF sont en 64D; le pipeline B v2 retient 61 variables canoniques. Les modèles anciens sont préservés et ne sont pas interchangeables pour une comparaison finale directe.
- A : checkpoint, génération et métriques historiques existent en 64D; les diagnostics précédents indiquent que 100 % des 1 200 exemples A0 enfreignaient au moins une contrainte de base. Ce modèle n'est pas une validation de plausibilité réussie.
- B : le checkpoint historique est B v1/64D. B v2 n'a pas de checkpoint entraîné. La calibration v2.5 existe; elle n'est pas un entraînement.
- C : aucun fichier d'implémentation ou checkpoint C n'existait avant cette finalisation. Un entraînement commun A61/Bv2.2/C61 est maintenant préparé, avec conditionnement C par échantillonnage de classe inverse-racine carrée.
- Classification : les résultats historiques Real-only/SMOTE utilisent 64D et le test réel. Ils ne sont donc pas réutilisés comme métriques finales 61D.
- Test : le test a été utilisé dans les résultats historiques inscrits dans BILAN_ETAPE1.md. Il n'est donc pas historiquement vierge. Le nouveau pipeline ne le lit pas pendant l'entraînement/calibration; son script final évalue les cinq classifieurs en une passe après gel. Cette limite doit rester dans le rapport de jury.

## Corrections et vérifications faites

Le schéma plausibility_constraints_v2_2_proposed.json déclare les quatre bornes candidates de compteurs comme audit_only. Le validateur v2 les rapporte sans invalider une ligne; les pénalités exigent un poids nul quand les compteurs sont audit-only. Les schémas antérieurs qui plaçaient les compteurs sous hard gardent leur ancien comportement.

Le chemin réel de calibration reste float64 jusqu'à l'inversion. Une copie float32 séparée alimente les réseaux. Le validateur strict, ses tolérances, les sentinelles et les données n'ont pas été élargis ou réparés.

Le préflight B v2.2 a réussi : générateur 61D, critique scalaire, gradients finis, 120/120 lignes réelles du monitor valides, et fixture de compteur enfreinte rapportée sans invalider l'échantillon. Les checkpoints historiques A0/B v1 ont conservé leurs empreintes.

Les tests artificiels v2.2 exécutés le 19 décembre 2026 : **27/27 réussis**. Ils couvrent notamment les contraintes strictes, l'intégralité réellement incorrecte, les bornes, l'ordre, la sentinelle et les compteurs audit-only. Aucun entraînement n'a été lancé dans cette phase.

## Code préparé

- src/training/train_conditional_wgan_gp_61d.py entraîne une variante A61, B v2.2 ou C61 sur les mêmes features et le même train_fit. Les checkpoints sont versionnés et l'écriture refuse l'écrasement.
- configs/model_abc_61d_training_proposed.yaml définit 40 époques, 50 étapes par époque, batch 128, 5 critiques par mise à jour, une graine commune et un échantillon plafond de 50 000 par classe. Sur CPU uniquement, ce volume représente 30 000 mises à jour du critique et 6 000 mises à jour du générateur pour les trois modèles; aucune durée acceptable n'a été démontrée.
- src/generation/generate_61d_model.py génère des tables de qualité ou des ajouts calculés pour porter chaque classe au plafond de 5 000, sans réparation des valeurs.
- src/evaluation/evaluate_synthetic_61d_train_only.py compare les distributions, KS, corrélations, violations dures, compteurs audit, doublons exacts et distances aux réels du train.
- src/evaluation/train_classifiers_61d.py prépare Real-only, Real+SMOTE et Real+Synthétique A/B/C dans un espace commun de 61 features.
- src/evaluation/evaluate_final_classification_61d.py effectue une seule lecture en flux du test pour les cinq classifieurs déjà gelés. Ce script n'a pas été exécuté.

## Limites matérielles

Environnement : Python 3.13.2, PyTorch 2.10.0 CPU, 8 cœurs, 16.84 Go RAM totale avec environ 1.06 Go disponible au moment de l'audit; CUDA indisponible. Données préparées : environ 5.6 Go sur disque; espace libre environ 37.8 Go. Le train 61D en lots et le plafond de 50 000 par classe sont possibles, mais le calcul répété du gradient penalty est coûteux sur CPU. Aucun entraînement long n'a été tenté sans mesure de débit et sans marge mémoire suffisante.

## Étapes obligatoires avant le rapport final

1. Exécuter un benchmark court versionné pour mesurer le temps par étape CPU et vérifier le pic mémoire.
2. Entraîner les trois checkpoints A61, B v2.2 et C61; conserver losses, ratios/cosinus, contrôles monitor et checkpoints versionnés.
3. Générer les échantillons de qualité et les ajouts de classification; valider la plausibilité, la diversité, les distributions, KS, corrélations et duplications.
4. Entraîner et geler les cinq Random Forest 61D avec mêmes paramètres et données de départ; enregistrer leurs empreintes.
5. Vérifier les scripts, données d'entrée, hyperparamètres, métriques et artefacts gelés, puis seulement lancer le script d'évaluation final une fois.
6. Actualiser le rapport et les figures à partir des véritables fichiers produits.

**Périmètre de cette phase :** aucun entraînement, optimiseur ou génération synthétique n'a été exécuté. Aucun accès à test.csv n'a eu lieu pendant cette finalisation. Aucune donnée source ni checkpoint historique n'a été modifié.

