# CyberVision Gen — état du projet

Mise à jour : 19 décembre 2026. État : **pipeline expérimental 61D exécutable pour un smoke test; projet non finalisé scientifiquement**.

## Réalisé et vérifié

- Préparation CIC-IDS2017 déjà en place : dédoublonnage avant split, 61 features numériques, traitement documenté des NaN/Inf, normalisation ajustée sur train_fit. Les trois classes sous 50 observations après dédoublonnage sont exclues : Heartbleed (11), Infiltration (36), Web Attack Sql Injection (21).
- Split historique par fichier source × label, avec les premiers 70 % des lignes uniques par groupe en train et le reste en test. L’ordre temporel réel et la fuite entre sessions n’ont pas pu être confirmés, faute de timestamps/provenance ligne à ligne.
- Prototypes E1 (`asinh` signé), E2 (quatre flags) et E5 (sept triplets) : tests réussis. E1/E2 sont intégrés dans un nouveau modèle MLP conditionnel v3; E5 reste expérimental.
- Mapping row-major 61→8×8, 3 positions de padding et masque booléen explicite; aller-retour table/matrice testé. Des exemples réels train_monitor et générés sont exportés et visualisés.
- Smoke A/B/C depuis initialisation aléatoire, 2 updates générateur par modèle, puis 5 échantillons/classe/modèle. Checkpoints, losses, matrices, CSV et validation enregistrés dans des chemins versionnés.
- Suite avant cette mission : **63 tests passés, 9 sous-tests passés**. Après ajout des tests v4 : **65 tests passés, 9 sous-tests passés**.
- Checkpoints A0/B historiques protégés par empreinte pendant le smoke; aucun ancien checkpoint n’a servi d’initialisation.

## Résultat expérimental négatif

Pour chacun des modèles A/B/C v3 : 60 lignes (5 par classe), 0 valeur non finie, 0 violation binaire, 0 doublon exact interne, 0 doublon exact détecté contre train_fit, mais **60/60 lignes invalides** selon le validateur strict. Le smoke est trop court pour inférer la convergence ou l’utilité applicative. Il n’est pas présenté comme un résultat scientifique final.

## Investigation et smoke correctif v4 A

- Diagnostic v3 détaillé dans `reports/diagnostic_invalidity_hybrid_v3.md` et les tables `hybrid_v3_smoke_*`. Cause directe majeure : variables entières émises en continu ; autre conflit confirmé : règles dures de non-négativité sur des features négatives observées dans train_fit. E1/E2 ne présentent pas de défaut numérique ou binaire dans les sorties auditées.
- Nouvelle variante isolée A v4 avec quantification STE pour les 33 variables entières et projection non négative uniquement pour les features sans négatifs observés dans l'audit train_fit. Aucun clipping post-génération ; les variables avec négatifs observés restent signées.
- Smoke A v4 : 40 mises à jour générateur et critic, gradients finis, 5 lignes par classe. Violations entières : 1 560 → 0 ; non-négatives : 1 358 → 391 ; ordre : 329 → 268. Le taux strict de lignes invalides reste **60/60 (100 %)** : critère d'amélioration globale non atteint.
- **B/C v4 non démarrés**. Priorités : clarifier les valeurs négatives contradictoires et tester E5 conjoint sur les triplets. Détails : `reports/correction_strategy_hybrid_v4.md`, `reports/EXPERIMENTAL_RESULTS_v4.md`.
- Checkpoint A v4 expérimental et non convergé : `models/experiments/hybrid_v4_a_smoke/a_hybrid_v4_a_smoke.pt`. Checkpoints historiques et v3 protégés inchangés.

## Phase 1 diagnostic v4 et compatibilité E5/E1

- Recalcul des règles du CSV A v4 avec le validateur strict inchangé; détails par classe/règle et par feature dans `reports/diagnostic_invalidity_v4.md` et les tables `a_v4_*`.
- Label web attack avec caractère U+FFFD identifié explicitement; chaînes d'origine conservées, identifiants canoniques séparés dans `results/tables/class_label_encoding_map_v4.json`.
- Fréquences E5 par classe sur `train_fit` obtenues par lecture par chunks, sans `train_monitor` ni `test.csv`; table `results/tables/e5_state_frequencies_train_fit_by_class.csv`.
- Compatibilité E5/E1 documentée et tests synthétiques de composition ajoutés; aucun prototype, modèle ou checkpoint v3/v4 modifié. Pas d'entraînement v5.
- Décision : E5 est techniquement intégrable pour ses sept triplets; elle ne résout pas les contradictions de signe, Flow IAT, moniteurs ou support marginal. Développer un prototype v5 isolé est justifié; mesurer à nouveau la RAM avant tout smoke.

## Prototype A v5 — validation incomplète

- Le décodeur v5 a été modifié pour les triplets mixtes : delta entier strictement positif pour les états à écart, ratio continu pour le cas min < mean < max; Active/Idle restent continus. v3/v4 et leurs checkpoints inchangés.
- Ajout de `tests/models/test_hybrid_v5_technical.py`, mais la première collecte a échoué pour une faute de syntaxe; corrigée ensuite. Tests non relancés, RAM mesurée 0,91–0,92 Gio.
- Rapports : `reports/ARCHITECTURE_A_V5.md`, `reports/VALIDATION_TECHNIQUE_A_V5.md`, `reports/V5_TRAINING_READINESS.md`.
- Statut **NO-GO** : la nouvelle architecture n'est pas techniquement validée, aucun entraînement ou génération v5 n'a eu lieu.

## Audit d'intégration A v5

- Audit `reports/V5_INTEGRATION_AUDIT.md` réalisé sur petits tenseurs CPU, sans entraînement/génération ni accès à test/monitor.
- Défaut trouvé et corrigé : les features entières hors triplets n'étaient pas quantifiées. STE ajouté à leur décodage natif; test couvrant les 33 entiers.
- Commande ciblée : `python -m pytest -p no:cacheprovider tests/models/test_hybrid_v5_technical.py -q` — **3 passed**. Tailles batch 1/4/12, 12 classes, E1/E2/E5, ordre, matrice et gradients couverts.
- Décision mise à jour : **PARTIAL GO uniquement pour un smoke A court après contrôle RAM**. Aucun entraînement lancé; pas de disponibilité pour entraînement complet ou passage B/C.

## Précontrôle du smoke expérimental A v5

- Rapport `reports/EXPERIMENTAL_RESULTS_A_V5.md` : smoke non exécuté car le runner actuel est un stub qui refuse toute mise à jour et la configuration est `technical_validation_only` / `training_enabled: false`.
- RAM au précontrôle : 2,04 Gio; CPU-only, PyTorch 2.10.0+cpu, un thread. Aucun checkpoint v3/v4 chargé ou modifié; aucune sortie synthétique v5 produite.
- Les résultats de qualité v5 restent non mesurés. Le runner et une configuration expérimentale plafonnée nécessitent une implémentation et une revue avant exécution.

## Runner A v5 implémenté — smoke non lancé

- `src/training/train_hybrid_v5.py` implémente un runner CPU A-only, train_fit uniquement, E1 train-only, E2 et E5 v5, avec gradient penalty mixte, journalisation par update, sauvegarde neuve et vérification des hashes historiques.
- `configs/model_hybrid_v5_smoke.yaml` est séparée de la config générale : batch 8, un critic update, maximum 40 updates générateur, 1 thread, seuil RAM 1 Gio, seed 95119.
- Tests ciblés : **7 passés** sur préparation fixture, batch, updates techniques, gradients, changement de poids et checkpoint temporaire.
- Aucun entraînement/génération réel v5 lancé. La préparation complète train_fit, RAM de pointe, checkpoint final et qualité synthétique restent non vérifiés. Décision : prêt à demander GO pour le smoke seulement; entraînement complet non autorisé.

## Audit post-smoke A v5

- Runner exécuté par l'utilisateur : checkpoint `models/experiments/hybrid_v5_a_smoke/a_hybrid_v5_smoke.pt`, 40 updates, 40 lignes d'historique finies. Checkpoint chargeable (weights_only), 347 767 octets; SHA-256 documenté dans `reports/V5_POST_SMOKE_AUDIT.md`.
- Comparaison avec une initialisation seed-identique : tous les tenseurs G ont changé; 8/9 tenseurs C ont changé; seul le biais scalaire final du critic est resté identique.
- Hashes des checkpoints A v3 et A v4 conformes aux hashes protégés au run. Provenance configurée : train_fit seulement; test/monitor non consultés.
- Mesures observées : RAM après 2,148 Gio. La durée 1,016 s couvre la boucle de mises à jour uniquement; le timer démarre après préparation train_fit et initialisation, donc le temps total de processus est inconnu.
- Décision : GO pour génération diagnostique limitée et validation v2.2 dans un nouveau dossier; aucune qualité statistique encore mesurée.

## Génération diagnostique A v5

- Génération depuis le checkpoint v5 seul, 5 échantillons × 12 classes = 60; seed de génération 20261221. Checkpoint SHA-256 inchangé.
- Validation v2.2 inchangée : 60/60 invalides; 0 non-finis, 0 violations entières, 0 flags binaires, 60 violations d'ordre (Flow IAT hors E5), 529 non-négativité + 8 cas Flow IAT Min non résolus, une borne Destination Port. 223 moniteurs empiriques non durs.
- Zéro doublon interne et zéro doublon exact détecté contre train_fit. Comparaison descriptive même taille v3/v4/v5 disponible dans `results/experiments/hybrid_v5_a_diagnostic/comparison_v3_v4_v5.csv`.
- Rapport `reports/V5_GENERATION_VALIDATION.md`. Résultat technique positif pour E5, mais plausibilité stricte insuffisante; B/C restent bloqués.

## Diagnostic signes et Flow IAT v5

- Analyse en lecture seule des sorties v5 et des audits train_fit : les 529 règles `nonnegative` portent sur 21 features; les négatifs générés sont souvent massifs par rapport à leur fréquence train_fit. Aucune donnée/règle n'a été modifiée.
- Les 60 inversions de Flow IAT sont toutes dues au Flow IAT Mean négatif; les 8 Flow IAT Min négatifs ne sont pas la sentinelle exacte -1 (aucun -1 généré). Flow IAT reste exclu E5.
- Table `results/tables/v5_sign_violations_by_feature.csv`; analyse et qualification sémantique prudente dans `reports/V5_SIGN_AND_FLOW_IAT_DIAGNOSIS.md`.
- Décision : GO conditionnel après clarification de provenance/sentinelles; pas de nouvelle architecture entraînée, B/C restent bloqués.

## Investigation provenance CIC-IDS2017

- Scripts ETL et paramètres train-only examinés; statistiques train_fit natives recalculées par chunks avec seuil négatif -1e-6, plus exemples techniques sans identifiants réseau.
- Débits globaux négatifs coïncident avec Flow Duration négative et correspondent aux formules taux/compteurs. La standardisation inversée ne justifie pas les négatifs substantiels; résidus sous 1e-6 exclus.
- Fichier/ligne brute non attribuables sans ambiguïté : colonnes de provenance temporaire retirées et intermédiaires supprimés; CSV bruts non rapprochés approximativement.
- Rapport `reports/CIC_IDS2017_NEGATIVE_VALUE_PROVENANCE.md`; tables `cic_negative_value_provenance.csv` et `cic_negative_trainfit_examples_anonymized.csv`.
- Décision : GO conditionnel après identification exporteur/provenance; aucun traitement A v6 implémenté.

## Préparation ciblée A v6

- Politique feature-par-feature dans `reports/A_V6_CONSTRAINT_POLICY.md`; architecture isolée proposée dans `reports/ARCHITECTURE_A_V6.md`.
- Conclusion : les sorties sélectivement contraintes P et gardées signées A/S sont formulables, mais le validateur v2.2 marque encore certaines features A comme strictement non négatives; sentinelles et négatifs rares exigent une décision sur l'état anomalie. Pour éviter de choisir arbitrairement une politique qui supprimerait ou sur-échantillonnerait les anomalies, aucun code v6, test, entraînement ou smoke n'a été créé/lancé.
- Statut **GO conditionnel après arbitrage documenté de la politique d'anomalies/sentinelles et du double compte-rendu v2.2 vs P/A/S/E**. Checkpoints v3/v4/v5 inchangés; B/C non démarrés.

## Non réalisé

- Entraînements complets A/B/C convergés, étude MLP/CNN, génération d’augmentation à échelle d’apprentissage.
- Comparaison aval Random Forest et MLP entre réel seul, SMOTE et synthétique A/B/C.
- Rapport final scientifique d’efficacité et évaluation indépendante vierge.

Le test historique a été utilisé dans des expériences antérieures; il ne peut pas être présenté comme vierge. `train_monitor` est une validation interne descriptive déjà utilisée lors de pilotes antérieurs. Aucun accès à `test.csv` n’a eu lieu dans cette mission.

## Ressources constatées

- Python 3.13.2; PyTorch 2.10.0+cpu; CUDA indisponible.
- 4 cœurs physiques, 8 logiques.
- RAM totale 15,69 Gio; disponible mesurée de 1,51 à 2,89 Gio pendant la mission, charge système 81–90 %.
- Disque C: environ 34,48 Gio libres à la dernière mesure.

Ces ressources permettent le smoke et les traitements par chunks, pas un engagement sûr sur les entraînements complets. Une machine GPU locale ou externe n’est pas connectée à cette session.

## Arbitrage final du protocole A v6 — 19 décembre 2026

- Rapport documentaire créé : `reports/A_V6_FINAL_EXPERIMENTAL_PROTOCOL.md`.
- Décision de conception : E5 conservé sur les trois triplets de longueurs et Active/Idle; temporairement suspendu sur Fwd/Bwd IAT; Flow IAT exclu du E5 actuel.
- `-1` est traité comme modalité candidate exacte distincte des autres négatifs pour Flow IAT Min et les deux Init_Win_bytes; aucune signification métier n'est affirmée. Aucune correction de données.
- Architecture classée P/A/S avec moniteurs E; Destination Port a une comparaison dédiée entre entier borné STE, tête discrète et voie hiérarchique. Le choix dépendra des fréquences, de la diversité et des gradients, pas du seul coût.
- Validateur v2.2 maintenu inchangé et publié séparément du rapport qualifié P/A/S/E. Aucun taux de validité combiné.
- **Décision : GO conditionnel pour implémenter A v6 isolément; NO-GO pour démarrer un smoke sans revue des préconditions et approbation explicite.** Aucun code, test, entraînement ou génération n'a été lancé.

## Revue technique finale avant implémentation A v6 — 19 décembre 2026

- Revue read-only enregistrée dans `reports/A_V6_PRE_IMPLEMENTATION_REVIEW.md`. Sources examinées : protocole/architecture/politique v6, prototypes E1/E2/E5, générateur et runner v5, tests existants lus mais non exécutés, tables de supports train_fit et fréquences conditionnelles des modalités.
- Audit des 37 features P dans les artefacts train_fit : **0 valeur négative sous −1e-6 pour chacune**. Minima reconstruits natifs parfois proches de zéro (résidus float64); aucune donnée n'a été ouverte ni modifiée.
- Incompatibilités de code identifiées : v5 transmet des flags sigmoid au critic, applique E5 aux sept triplets, n'impose pas les domaines positifs P ni la borne du port, et son GP continu-only interpole encore les coordonnées discrètes. L'E5 encode les écarts ≤1e-6 comme égalités, donc le round-trip n'est pas exact sous ce seuil.
- Modalités `−1` : fréquences par classe documentées; aucun encodeur de modalité n'existe. La tolérance 1e-6 ne prouve pas une séparation exacte pour la variable continue Flow IAT Min. Gradients STE propres aux branches non vérifiés.
- Destination Port : recommandation pour prototype isolé — code hiérarchique 16 bits hard-forward/ST; aucune validation entraînée.
- **Décision : NO-GO pour l'implémentation intégrée et le smoke immédiats; GO conditionnel pour prototypes techniques isolés après spécification GP/sentinelles/flags/E5.** Aucun code, test, config, checkpoint, entraînement, génération ou modification historique n'a été créé/exécuté.

## Finalisation — 26 décembre 2026

État : **A, B, C entraînés et évalués**. Pipeline `src/final/`, résultats `results/final/`, rapport `reports/RAPPORT_FINAL_FICHE11.md`. Les sections précédentes sont conservées comme historique. Le test a été ouvert une fois après gel : ne plus l'utiliser pour choisir un modèle.
