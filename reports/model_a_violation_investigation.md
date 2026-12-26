# Investigation des violations A0 et de `Flow IAT Min = -1`

## Périmètre et précautions

Analyse en lecture seule des 1 200 sorties A0 (`data/synthetic/model_a_samples.csv`) et du seul fichier `data/processed/train.csv` pour retrouver les sentinelles. Aucun entraînement n'a été lancé. Le fichier test, les données CIC brutes et le checkpoint n'ont pas été lus ni modifiés. Les taux par règle comptent des violations de contraintes ; une même ligne peut violer plusieurs règles.

## A0 : fréquence par classe

Le validateur détecte **1200/1200** lignes invalides. Les 100 échantillons de chacune des 12 classes sont concernés.

| Classe | Échantillons | Lignes invalides | Taux invalide |
|---|---:|---:|---:|
| BENIGN | 100 | 100 | 100.0% |
| Bot | 100 | 100 | 100.0% |
| DDoS | 100 | 100 | 100.0% |
| DoS GoldenEye | 100 | 100 | 100.0% |
| DoS Hulk | 100 | 100 | 100.0% |
| DoS Slowhttptest | 100 | 100 | 100.0% |
| DoS slowloris | 100 | 100 | 100.0% |
| FTP-Patator | 100 | 100 | 100.0% |
| PortScan | 100 | 100 | 100.0% |
| SSH-Patator | 100 | 100 | 100.0% |
| Web Attack � Brute Force | 100 | 100 | 100.0% |
| Web Attack � XSS | 100 | 100 | 100.0% |

## A0 : familles de règles

| Famille | Violations de règles (non exclusives) |
|---|---:|
| bounds | 1078 |
| cross_feature_coherence | 9316 |
| integrality | 34656 |
| min_mean_max | 4969 |
| monitoring_only | 0 |
| negative | 28090 |
| nonfinite | 0 |

Les règles/relations non nulles sont détaillées ci-dessous ; fréquence = occurrences de violation sur toutes les classes, et le taux affiché est le maximum observé dans une classe.

| Famille | Règle ou relation | Classes touchées | Occurrences | Taux max/classe |
|---|---|---:|---:|---:|
| bounds | Destination Port [0,65535] | 12 | 579 | 72.0% |
| bounds | Init_Win_bytes_backward in -1 or [0,65535] | 10 | 362 | 46.0% |
| bounds | Init_Win_bytes_forward in -1 or [0,65535] | 8 | 137 | 31.0% |
| cross_feature_coherence | Avg Bwd Segment Size = Bwd Packet Length Mean | 12 | 1200 | 100.0% |
| cross_feature_coherence | Avg Fwd Segment Size = Fwd Packet Length Mean | 12 | 1200 | 100.0% |
| cross_feature_coherence | Fwd Header Length.1 = Fwd Header Length | 12 | 1200 | 100.0% |
| cross_feature_coherence | Fwd PSH Flags <= Total Fwd Packets | 12 | 928 | 91.0% |
| cross_feature_coherence | PSH Flag Count <= Total Fwd Packets + Total Backward Packets | 12 | 624 | 69.0% |
| cross_feature_coherence | SYN Flag Count <= Total Fwd Packets + Total Backward Packets | 12 | 951 | 92.0% |
| cross_feature_coherence | Subflow Bwd Packets = Total Backward Packets | 12 | 1200 | 100.0% |
| cross_feature_coherence | Subflow Fwd Packets = Total Fwd Packets | 12 | 1200 | 100.0% |
| cross_feature_coherence | URG Flag Count <= Total Fwd Packets + Total Backward Packets | 12 | 813 | 82.0% |
| integrality | Bwd Header Length | 12 | 1184 | 100.0% |
| integrality | Bwd IAT Max | 12 | 592 | 70.0% |
| integrality | Bwd IAT Min | 12 | 881 | 91.0% |
| integrality | Bwd IAT Total | 9 | 46 | 18.0% |
| integrality | Bwd Packet Length Max | 12 | 1198 | 100.0% |
| integrality | Bwd Packet Length Min | 12 | 1200 | 100.0% |
| integrality | Destination Port | 12 | 1200 | 100.0% |
| integrality | Down/Up Ratio | 12 | 1200 | 100.0% |
| integrality | Fwd Header Length | 12 | 1059 | 99.0% |
| integrality | Fwd Header Length.1 | 12 | 1023 | 98.0% |
| integrality | Fwd IAT Max | 11 | 176 | 57.0% |
| integrality | Fwd IAT Min | 12 | 932 | 94.0% |
| integrality | Fwd PSH Flags | 12 | 1200 | 100.0% |
| integrality | Fwd Packet Length Max | 12 | 1199 | 100.0% |
| integrality | Fwd Packet Length Min | 12 | 1200 | 100.0% |
| integrality | Init_Win_bytes_backward | 12 | 1199 | 100.0% |
| integrality | Init_Win_bytes_forward | 12 | 1198 | 100.0% |
| integrality | Max Packet Length | 12 | 1200 | 100.0% |
| integrality | Min Packet Length | 12 | 1200 | 100.0% |
| integrality | PSH Flag Count | 12 | 1200 | 100.0% |
| integrality | SYN Flag Count | 12 | 1200 | 100.0% |
| integrality | Subflow Bwd Bytes | 12 | 1185 | 100.0% |
| integrality | Subflow Bwd Packets | 12 | 1200 | 100.0% |
| integrality | Subflow Fwd Bytes | 12 | 1200 | 100.0% |
| integrality | Subflow Fwd Packets | 12 | 1200 | 100.0% |
| integrality | Total Backward Packets | 12 | 1200 | 100.0% |
| integrality | Total Fwd Packets | 12 | 1200 | 100.0% |
| integrality | Total Length of Bwd Packets | 12 | 1189 | 100.0% |
| integrality | Total Length of Fwd Packets | 12 | 1200 | 100.0% |
| integrality | URG Flag Count | 12 | 1200 | 100.0% |
| integrality | act_data_pkt_fwd | 12 | 1200 | 100.0% |
| integrality | min_seg_size_forward | 12 | 1195 | 100.0% |
| min_mean_max | Active Min <= Active Mean <= Active Max | 12 | 973 | 97.0% |
| min_mean_max | Bwd IAT Min <= Bwd IAT Mean <= Bwd IAT Max | 12 | 694 | 90.0% |
| min_mean_max | Bwd Packet Length Min <= Bwd Packet Length Mean <= Bwd Packet Length Max | 10 | 512 | 87.0% |
| min_mean_max | Flow IAT Min <= Flow IAT Mean <= Flow IAT Max | 10 | 365 | 78.0% |
| min_mean_max | Fwd IAT Min <= Fwd IAT Mean <= Fwd IAT Max | 12 | 406 | 89.0% |
| min_mean_max | Fwd Packet Length Min <= Fwd Packet Length Mean <= Fwd Packet Length Max | 11 | 612 | 85.0% |
| min_mean_max | Idle Min <= Idle Mean <= Idle Max | 12 | 897 | 91.0% |
| min_mean_max | Min Packet Length <= Packet Length Mean <= Max Packet Length | 10 | 510 | 76.0% |
| negative | Active Max | 12 | 670 | 79.0% |
| negative | Active Mean | 12 | 702 | 81.0% |
| negative | Active Min | 12 | 620 | 77.0% |
| negative | Active Std | 12 | 707 | 75.0% |
| negative | Average Packet Size | 10 | 275 | 55.0% |
| negative | Avg Bwd Segment Size | 10 | 304 | 61.0% |
| negative | Avg Fwd Segment Size | 11 | 369 | 66.0% |
| negative | Bwd Header Length | 12 | 700 | 75.0% |
| negative | Bwd IAT Max | 11 | 454 | 56.0% |
| negative | Bwd IAT Mean | 12 | 570 | 75.0% |
| negative | Bwd IAT Min | 12 | 632 | 76.0% |
| negative | Bwd IAT Std | 12 | 464 | 70.0% |
| negative | Bwd IAT Total | 11 | 543 | 86.0% |
| negative | Bwd Packet Length Max | 10 | 313 | 56.0% |
| negative | Bwd Packet Length Mean | 10 | 287 | 73.0% |
| negative | Bwd Packet Length Min | 12 | 490 | 67.0% |
| negative | Bwd Packet Length Std | 10 | 299 | 53.0% |
| negative | Bwd Packets/s | 11 | 455 | 51.0% |
| negative | Destination Port | 12 | 578 | 72.0% |
| negative | Down/Up Ratio | 10 | 278 | 56.0% |
| negative | Flow Bytes/s | 12 | 633 | 69.0% |
| negative | Flow Duration | 8 | 212 | 50.0% |
| negative | Flow IAT Max | 9 | 210 | 49.0% |
| negative | Flow IAT Mean | 9 | 248 | 61.0% |
| negative | Flow IAT Min | 12 | 461 | 51.0% |
| negative | Flow IAT Std | 10 | 238 | 75.0% |
| negative | Flow Packets/s | 12 | 506 | 67.0% |
| negative | Fwd Header Length | 12 | 600 | 66.0% |
| negative | Fwd Header Length.1 | 12 | 403 | 57.0% |
| negative | Fwd IAT Max | 10 | 234 | 62.0% |
| negative | Fwd IAT Mean | 9 | 243 | 51.0% |
| negative | Fwd IAT Min | 12 | 594 | 85.0% |
| negative | Fwd IAT Std | 9 | 273 | 64.0% |
| negative | Fwd IAT Total | 9 | 257 | 66.0% |
| negative | Fwd PSH Flags | 12 | 679 | 75.0% |
| negative | Fwd Packet Length Max | 11 | 414 | 53.0% |
| negative | Fwd Packet Length Mean | 11 | 382 | 68.0% |
| negative | Fwd Packet Length Min | 12 | 437 | 54.0% |
| negative | Fwd Packet Length Std | 11 | 360 | 68.0% |
| negative | Fwd Packets/s | 12 | 459 | 65.0% |
| negative | Idle Max | 12 | 487 | 78.0% |
| negative | Idle Mean | 12 | 419 | 71.0% |
| negative | Idle Min | 12 | 444 | 82.0% |
| negative | Idle Std | 12 | 579 | 70.0% |
| negative | Max Packet Length | 10 | 326 | 50.0% |
| negative | Min Packet Length | 12 | 490 | 65.0% |
| negative | PSH Flag Count | 7 | 94 | 28.0% |
| negative | Packet Length Mean | 10 | 261 | 48.0% |
| negative | Packet Length Std | 10 | 276 | 50.0% |
| negative | Packet Length Variance | 12 | 391 | 57.0% |
| negative | SYN Flag Count | 12 | 701 | 80.0% |
| negative | Subflow Bwd Bytes | 12 | 691 | 74.0% |
| negative | Subflow Bwd Packets | 12 | 618 | 81.0% |
| negative | Subflow Fwd Bytes | 11 | 454 | 61.0% |
| negative | Subflow Fwd Packets | 12 | 500 | 56.0% |
| negative | Total Backward Packets | 12 | 594 | 77.0% |
| negative | Total Fwd Packets | 12 | 524 | 61.0% |
| negative | Total Length of Bwd Packets | 12 | 503 | 58.0% |
| negative | Total Length of Fwd Packets | 11 | 478 | 59.0% |
| negative | URG Flag Count | 12 | 554 | 63.0% |
| negative | act_data_pkt_fwd | 12 | 576 | 72.0% |
| negative | min_seg_size_forward | 12 | 577 | 83.0% |

Les CSV `a0_violations_by_rule_class.csv`, `a0_violations_by_category_class.csv`, `a0_violations_by_feature_class.csv` et `a0_invalid_rows_by_class.csv` conservent les comptages et dénominateurs détaillés. Le tableau par variable distingue intégralité, négativité, bornes, ordre min/moyenne/max et cohérence entre variables. Les moniteurs empiriques restent informatifs et ne sont pas comptés comme violations dures.

## Occurrences réelles de `Flow IAT Min = -1`

Le comptage du train entier retrouve **2308 lignes**, réparties par classe dans `flow_iat_min_sentinel_counts_full_train.csv`. Les cinq lignes ci-dessous sont précisément celles retrouvées dans l'échantillon de validation déterministe de 1 000 lignes par classe (graine 73). Valeurs reconstruites par inversion du scaler train et identifiées par leur numéro de ligne dans `train.csv` (en-tête inclus) ; aucune ligne n'a été filtrée ou réparée.

| Ligne CSV train | Classe | Min reconstruit | Moyenne IAT | Max IAT |
|---:|---|---:|---:|---:|
| 60227 | BENIGN | -0.999999999709 | 4.8727e+06 | 6.88e+07 |
| 1551050 | BENIGN | -0.999999999709 | 4837.32 | 6.62962e+06 |
| 1709445 | BENIGN | -0.999999999709 | 74101 | 3.15e+07 |
| 1255099 | SSH-Patator | -0.999999999709 | 216975 | 2.05994e+06 |
| 1238350 | SSH-Patator | -0.999999999709 | 221680 | 2.33619e+06 |

Le prétraitement n'a pas conservé `__source_file` / `__source_row` dans les CSV finaux et a supprimé ses fichiers intermédiaires. L'attribution certaine à l'un des CSV d'origine n'est donc plus disponible depuis les artefacts préparés ; elle n'est pas déduite du seul numéro de ligne. Les détails reconstruits (durée, nombre de paquets, port et min IAT directionnels quand présents) se trouvent dans `flow_iat_min_sentinel_rows.csv`. Il faut consulter séparément la provenance historique si elle a été archivée avant de conclure à une erreur de capteur, de calcul ou d'import.

## Causes probables des invalidités A0

Le générateur A0 a été entraîné dans l'espace standardisé et produit des vecteurs continus sans mécanisme de projection vers le domaine tabulaire. L'inversion du StandardScaler dans `generate_model_a.py` applique une transformation affine float32, mais ne garantit ni intégralité des compteurs/ports, ni non-négativité, ni bornes, ni ordre statistique, ni égalités structurelles. Les violations observées sont donc cohérentes avec la conception du modèle A0. Les CSV synthétiques sont des sorties existantes et restent inchangés.

## Corrections possibles, sans altérer les sorties A0

1. Dans la génération, conserver le calcul d'inversion en float64 et ne l'appliquer qu'une seule fois ; cela réduit le bruit numérique, mais ne résout pas la plausibilité.
2. Séparer les variables continues, les entières/comptes, ports bornés, sentinelles et relations déterministes dans un schéma explicite partagé par validation et génération.
3. Introduire dans B une pénalité de plausibilité différentiable pour non-négativité, intégralité approchée, bornes et relations d'ordre ; calibrer ses poids et suivre chaque violation par famille.
4. Ajouter progressivement des transformations de sortie adaptées (ex. sorties positives/bornées et projection des comptes) ou une pénalité ciblée pour les relations exactes. Mesurer les effets sur la qualité marginale, les corrélations et la diversité pour éviter une conformité artificielle.
5. Évaluer les sentinelles séparément : maintenir `Flow IAT Min=-1` comme cas non résolu jusqu'à l'examen de la source ; ne pas le corriger automatiquement.

## Conditions préalables au modèle B

- Valider et versionner le schéma de contraintes avec le professeur / la définition CICFlowMeter, notamment les règles de comptes et les relations dures confirmées sur le train.
- Examiner la provenance des cinq sentinelles, ou documenter explicitement cette limite si les fichiers intermédiaires ne sont pas récupérables.
- Fixer le protocole B : pénalité(s), poids, métriques de suivi, graines, critères d'arrêt et comparaison au checkpoint A0 inchangé.
- Garder le test réel tenu à l'écart et annoncer toute opération post-génération (projection, arrondi ou filtrage) comme une variante séparée.

## Limites

Les comptages sont conditionnés par les 64 variables sélectionnées et les règles codées dans le validateur. Une relation d'octets de sous-flux n'est pas imposée comme égalité : elle est seulement suivie. Ce diagnostic n'établit pas que les autres statistiques ou dépendances du trafic sont réalistes.
