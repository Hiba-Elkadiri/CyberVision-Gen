# A v6 — politique de contraintes par feature

## Base de décision

Références : `CIC_IDS2017_NEGATIVE_VALUE_PROVENANCE.md`, `V5_GENERATION_VALIDATION.md`, `V5_SIGN_AND_FLOW_IAT_DIAGNOSIS.md`, et règles exactes de `plausibility_constraints_v2_2_proposed.json`. Le schéma v2.2 reste inchangé. Classification sémantique prudente; l'existence d'un négatif train_fit n'en fait pas une valeur valide. Inversement, une règle hard existante ne prouve pas à elle seule une origine sans anomalie.

Codes : **P** contrainte physique/mathématique certaine; **A** signe attendu mais observations/provenance ambiguës; **S** sentinelle candidate sans sens établi; **E** relation empirique à garder en moniteur.

## Features entières (33)

| Feature | Classe v6 proposée | Traitement envisagé |
|---|---|---|
| Bwd Header Length | A | STE entier, signé; ne pas softplus avant résolution des 22 négatifs train_fit extrêmes. |
| Bwd IAT Max | A | STE entier; valeur signée conservée, distribution train observée non négative. |
| Bwd IAT Min | A | STE entier; conserver signé; triplet E5 seulement si encoder les données ne force pas une interprétation des anomalies. |
| Bwd IAT Total | A | STE entier; conserver signed sans projection positive avant investigation. |
| Bwd Packet Length Max | P | Entier et non négatif par définition de longueur. |
| Bwd Packet Length Min | P | Entier et non négatif par définition. |
| Destination Port | P | Entier borné [0,65535], tête discrète/bornée (pas clipping). |
| Down/Up Ratio | A | Entier selon lineage CIC local; conserver signed/support observé, ne pas inférer une borne physique additionnelle. |
| Flow Duration | A | Entier signé; négatifs réels et règle v2.2 contradictoire; aucune contrainte positive en v6 avant arbitrage. |
| Fwd Header Length | A | Entier signé; négatifs rares extrêmes compatibles overflow, origine à confirmer. |
| Fwd IAT Max | A | Entier; triplet E5; ne pas présumer la non-négativité absolue des lignes atypiques. |
| Fwd IAT Min | A | Entier; 10 négatifs train_fit, dont 8 à -1 sans sens confirmé; ne pas traiter -1 en sentinelle confirmée. |
| Fwd IAT Total | A | Entier; support train_fit non négatif; valeur sémantique attendue positive, mais règles globales restent auditables. |
| Fwd PSH Flags | P | Binaire {0,1}; compte événement borné sémantiquement par paquets, le contrôle directionnel reste monitor tant que non prouvé universel. |
| Fwd Packet Length Max | P | Entier non négatif. |
| Fwd Packet Length Min | P | Entier non négatif. |
| Init_Win_bytes_backward | S | Entier; modalité -1 séparée sans l'interpréter, domaine ordinaire candidat [0,65535]. |
| Init_Win_bytes_forward | S | Entier; modalité -1 séparée sans l'interpréter, domaine ordinaire candidat [0,65535]. |
| Max Packet Length | P | Entier non négatif. |
| Min Packet Length | P | Entier non négatif. |
| PSH Flag Count | P | Binaire {0,1} selon dataset, sans loi d'égalité avec Fwd PSH ajoutée. |
| SYN Flag Count | P | Binaire {0,1}. |
| Subflow Bwd Bytes | P | Compte d'octets non négatif; égalité avec total bytes reste E. |
| Subflow Bwd Packets | P | Compte paquets entier non négatif; égalité avec total packets reste E. |
| Subflow Fwd Bytes | P | Compte d'octets non négatif; égalité avec total bytes reste E. |
| Subflow Fwd Packets | P | Compte paquets entier non négatif; égalité avec total packets reste E. |
| Total Backward Packets | P | Compte paquets entier non négatif. |
| Total Fwd Packets | P | Compte paquets entier non négatif. |
| Total Length of Bwd Packets | P | Total d'octets entier non négatif. |
| Total Length of Fwd Packets | P | Total d'octets entier non négatif. |
| URG Flag Count | P | Binaire {0,1} selon features sélectionnées. |
| act_data_pkt_fwd | A | Entier; négatifs synthétiques v5 non observés en train, mais définition et export à confirmer avant clamp positif. |
| min_seg_size_forward | A | Entier; 30 négatifs rares train_fit, dont -1; pas de sentinelle confirmée, pas de projection positive avant provenance. |

## Features continues (28)

| Features | Classe | Traitement envisagé |
|---|---|---|
| Average Packet Size, Packet Length Mean, Packet Length Std, Packet Length Variance | P | Non-négatives par définition des tailles/écarts statistiques; garder variance ≥0. |
| Fwd Packet Length Mean/Std, Bwd Packet Length Mean/Std | P | Moyennes, écarts types de longueurs de paquets : non négatifs. |
| Flow IAT Min, Flow IAT Mean, Flow IAT Max, Flow IAT Std | A/S | Signés jusqu'à clarification des anomalies; Flow IAT Min=-1 est sentinelle candidate. Exclure le triplet du E5 dur actuel. |
| Fwd IAT Mean, Fwd IAT Std, Bwd IAT Mean, Bwd IAT Std | A | IAT attendu non négatif mais signe/provenance de Min atypique; garder continus signés jusqu'à policy source. |
| Flow Bytes/s, Flow Packets/s | A | Débits globaux signés; négatifs train_fit liés arithmétiquement aux durées négatives. Ne pas softplus aveuglément. |
| Fwd Packets/s, Bwd Packets/s | P (sémantique) | Attendus non négatifs, aucun négatif train_fit; tête positive possible si le protocole confirme la sémantique directionnelle. |
| Active Min/Mean/Max/Std, Idle Min/Mean/Max/Std | P | Durées/écarts statistiques non négatifs; conserver E5 pour les triplets Active et Idle. |

Quatre flags sont inclus dans les 33 variables entières mais ont une tête E2 dédiée : `SYN Flag Count`, `Fwd PSH Flags`, `PSH Flag Count`, `URG Flag Count`; sortie {0,1} stricte. E5 reste sur Forward/Backward Packet Length, Packet Length, Fwd IAT, Bwd IAT, Active, Idle. Les relations Subflow/Total, y compris les égalités de bytes, sont **E**, pas contraintes dures.

## Cohérence avec train_fit et validateur

Train_fit soutient directement P pour les variables où aucun négatif n'est observé, mais ne constitue pas une preuve absolue de domaine. Les valeurs mathématiques de variance/longueurs/compteurs et bornes de port donnent une justification indépendante. Les rares négatifs headers/IAT/rates restent des anomalies ou observations ambiguës; ils ne doivent pas être reproduits à leur fréquence brute sans preuve.

Contradiction importante : v2.2 marque hard nonnegative Flow Duration, Flow IAT Max/Mean, Flow Bytes/s, Fwd/Bwd Header Length, etc. Cette policy exige de garder ces variables signées. Le validateur strict v2.2 continuera donc de les signaler si v6 émet des négatifs atypiques, même si la sortie v6 respecte la politique sélective. Il faut conserver les deux vues (strict historique et physique/sémantique qualifiée), sans modifier le schéma.

## Décisions bloquantes avant implémentation

1. Définir si les quelques négatifs train_fit de variables P (p. ex. longueurs bytes/subflow) sont anomalie source ou valeurs à reproduire; ne pas les supprimer ici.
2. Décider de la politique d'apprentissage des sentinelles candidates `Flow IAT Min=-1` et `Init_Win_bytes_*=-1`, sans leur inventer de signification.
3. Déterminer si Flow IAT Mean/Max négatifs et Flow Duration négatives constituent un état de qualité de données séparé; la provenance brute exacte est actuellement impossible.
4. Accepter explicitement que le validateur strict ne représente pas exactement cette politique sélective, et préenregistrer deux rapports distincts plutôt que d'affaiblir ses règles.

Conclusion de politique : fondation conceptuelle cohérente, mais protocole statistique des observations anormales/sentinelles et l'écart avec le validateur n'ont pas encore de décision scientifique. Aucun modèle v6 n'est implémenté dans cette étape.
