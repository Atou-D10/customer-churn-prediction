# Customer Churn Prediction : Machine Learning, Deep Learning et explicabilité

Projet portfolio de Data Science : prédire quels clients d'un opérateur télécom risquent de partir, avec quelle probabilité, et comment transformer cette prédiction en décision commerciale.

> **État d'avancement** : exploration, préparation des données, modèles de Machine Learning, évaluation et sauvegarde du modèle terminées. Réseau de neurones PyTorch, SHAP, API FastAPI et dashboard Streamlit **à venir** (voir la feuille de route). Tous les chiffres de ce document proviennent de l'exécution réelle du code des notebooks.

## 1. Problématique

Un opérateur perd régulièrement des clients (le *churn*). Acquérir un nouveau client coûte généralement plus cher que d'en conserver un. L'objectif est de :

- identifier les profils de clients à risque ;
- estimer la probabilité de départ de chaque client ;
- comparer plusieurs algorithmes de manière rigoureuse ;
- choisir une politique de contact qui tient compte du coût des offres de fidélisation et de la capacité d'une équipe commerciale.

Le modèle identifie des **associations et des facteurs de risque**. Il ne prétend pas établir pourquoi un client part.

## 2. Données

- **Source** : jeu de données d'exemple IBM « Telco Customer Churn », version Excel à 33 colonnes (`Telco_customer_churn.xlsx`).
- **Taille** : 7 043 clients, une ligne par client.
- **Cible** : `Churn Value` (1 = le client est parti, 0 = il est resté).
- **Répartition** : 1 869 partis (26,5 %) et 5 174 restés (73,5 %). Classes déséquilibrées de façon modérée.
- **Familles de variables** : profil (senior, partenaire, personnes à charge), relation (ancienneté, contrat, facturation électronique, moyen de paiement), services (téléphone, internet, options), facturation (mensuelle et totale).

Le fichier de données n'est **pas versionné** dans ce dépôt (bonne pratique : le dépôt contient le code, pas les données). Pour reproduire le projet, placer le fichier dans `data/raw/Telco_customer_churn.xlsx`.

## 3. Méthodologie

### 3.1 Compréhension des données et nettoyage

| Décision | Raison |
|---|---|
| Retrait de `CustomerID`, `Count`, `Country`, `State` | Identifiant unique ou colonnes constantes |
| Retrait de `City`, `Zip Code`, `Lat Long`, `Latitude`, `Longitude` | Haute cardinalité : 971 villes sur 1 129 ont 5 clients ou moins, risque de surapprentissage |
| Retrait de `Churn Label` | Doublon de la cible |
| Retrait de `Churn Reason` | **Fuite de données** : renseignée pour 100 % des clients partis et 0 % des restés |
| Retrait de `Churn Score` | **Fuite de données** : score calculé par IBM, sépare presque parfaitement les deux classes (restés de 5 à 80, partis de 65 à 100) |
| Retrait de `CLTV` | Formule de calcul inconnue, non reproductible en production |
| Retrait de `Gender` | Écart de churn de 0,8 point (26,9 % contre 26,2 %), et attribut sensible |
| `Total Charges` : 11 valeurs vides déguisées en texte remplacées par 0 | Ce sont des clients à 0 mois d'ancienneté, donc 0 $ facturé |

### 3.2 Analyse exploratoire : principaux constats

- **Ancienneté** : le churn baisse quand l'ancienneté augmente. 47,4 % entre 0 et 12 mois, 28,7 % entre 13 et 24, 20,4 % entre 25 et 48, 9,5 % au-delà. Environ 55 % des départs ont lieu pendant la première année.
- **Contrat** : 42,7 % de churn en contrat mensuel, 11,3 % à 1 an, 2,8 % à 2 ans.
- **Internet** : fibre 41,9 %, DSL 19,0 %, sans internet 7,4 %.
- **Moyen de paiement** : chèque électronique 45,3 %, contre 15 à 19 % pour les autres modes.
- **Options** : pour les clients ayant internet, la sécurité en ligne ou l'assistance technique vont avec un churn d'environ 15 %, contre environ 42 % sans. Les options de streaming montrent un écart négligeable (environ 3,5 points).
- **Variables de confusion contrôlées** : 68,7 % des clients fibre ont un contrat mensuel, et 78 % des clients en chèque électronique aussi. À contrat égal, l'écart de churn reste en faveur du DSL et des paiements automatiques, mais il diminue.
- **Effet de composition** : globalement les clients partis paient plus cher (74,4 $ contre 61,3 $ en moyenne mensuelle), mais à type de service égal ils paient moins. Le prix seul n'explique donc pas les départs.
- **Redondances** : les modalités « No internet service » (6 colonnes) et « No phone service » recopient `Internet Service` et `Phone Service`. Elles sont recodées en « No ».

### 3.3 Préparation et feature engineering

- Découpage **80 % entraînement (5 634 clients) / 20 % test (1 409 clients)**, stratifié sur la cible (26,54 % de churn dans les deux jeux), `random_state=42`. Le jeu de test n'est utilisé qu'à l'évaluation finale.
- Préprocesseur scikit-learn (`ColumnTransformer`) : standardisation des 3 variables numériques, encodage one-hot avec une colonne retirée par variable pour les 15 variables catégorielles. Il produit **22 variables**.
- Toutes les transformations qui apprennent quelque chose des données sont appliquées dans un `Pipeline`, donc recalculées sur l'entraînement uniquement à chaque pli de la validation croisée : **pas de fuite de données**.
- Variables fabriquées testées :
  - `nb_options` (nombre d'options souscrites) : signal net de 46 % de churn pour 1 option à 4,7 % pour 6 options. Piège identifié : la ligne « 0 option » mélange les clients sans internet (7,2 % de churn) et les clients avec internet sans option (51,6 %).
  - Tranche d'ancienneté : utile surtout pour les modèles linéaires.
  - Écart de facture (charge mensuelle moins charge moyenne historique) : **abandonnée**. Le groupe « stable » reflète surtout des clients récents (39,9 % de clients de 12 mois ou moins, contre environ 27 % dans les autres groupes).

### 3.4 Modélisation et évaluation

Les modèles sont comparés par **validation croisée à 5 plis sur l'entraînement**, avec ROC-AUC et PR-AUC (l'accuracy seule est trompeuse : 73,5 % pour un modèle qui ne détecte aucun client parti).

| Modèle | ROC-AUC (validation) | Écart-type des plis | PR-AUC (validation) |
|---|---|---|---|
| Baseline (prédit toujours « il reste ») | 0,5 par construction | | 0,265 (repère) |
| Régression logistique | 0,859 | 0,013 | 0,683 |
| Arbre de décision (profondeur 5) | 0,835 | | |
| Random Forest (300 arbres, profondeur 8) | 0,858 | 0,012 | 0,679 |
| XGBoost | 0,862 | 0,011 | 0,690 |

Constats :

- **Baseline** : accuracy 0,7346, recall 0,0.
- **Régression logistique** : accuracy 0,8129, recall 0,5793 (seuil 0,5).
- **Arbre de décision** : sans limite de profondeur, ROC-AUC de 1,0 à l'entraînement contre 0,662 en validation (surapprentissage). La profondeur 5 donne le meilleur score de validation (0,835).
- **Les trois modèles principaux sont statistiquement équivalents** : les différences (0,001 à 0,004) sont très inférieures à l'écart-type des plis (0,011 à 0,029).

#### Gestion du déséquilibre des classes

| Version (régression logistique) | ROC-AUC | PR-AUC | Recall (seuil 0,5) | Précision (seuil 0,5) |
|---|---|---|---|---|
| Sans rééquilibrage | 0,859 | 0,683 | 0,579 | 0,672 |
| Pondération des classes | 0,859 | 0,682 | 0,811 | 0,530 |
| SMOTE (dans le pipeline) | 0,858 | 0,681 | 0,808 | 0,536 |

Ni la pondération ni SMOTE n'améliorent le **classement** des clients : elles déplacent seulement le point de fonctionnement (plus de recall, moins de précision), comme le ferait un seuil plus bas. Elles ne sont donc pas retenues ; le seuil est réglé avec des coûts métier (voir plus bas).

#### Réglage de XGBoost

Recherche aléatoire (20 combinaisons, validation croisée à 5 plis) : meilleure combinaison `max_depth=2`, `learning_rate=0.02`, `n_estimators=500`, `subsample=0.8`, `min_child_weight=5`, pour un ROC-AUC de validation de 0,8651 (+0,003 par rapport au modèle initial, sous le bruit des plis). Les données demandent un modèle très simple et prudent, ce qui explique les performances proches de la régression logistique. Plusieurs paramètres gagnants sont au bord de la grille testée.

### 3.5 Choix du modèle

**XGBoost** est retenu comme modèle principal : modèle très utilisé en entreprise, explicable via SHAP, et marge de réglage. Ce choix **n'est pas justifié par l'écart de score**, qui n'est pas concluant. La régression logistique reste le modèle de référence, simple et directement interprétable.

## 4. Résultats sur le jeu de test

Évaluation unique, après tous les choix.

| Modèle | ROC-AUC test | PR-AUC test |
|---|---|---|
| XGBoost réglé | 0,855 | 0,673 |
| Régression logistique | 0,849 | 0,646 |
| Repère PR-AUC (aucune compétence) | | 0,265 |

Les deux modèles perdent environ 0,01 de ROC-AUC par rapport à la validation croisée : le score de validation était légèrement optimiste, puisque le modèle et ses réglages ont été choisis dessus. Avec 1 409 clients dont environ 374 partis, l'écart entre les deux modèles reste dans la marge d'incertitude : **XGBoost est légèrement devant, de façon non concluante**.

### 4.1 Seuil de décision et coût métier

Le seuil est choisi **sur l'entraînement** (probabilités de validation croisée) puis appliqué une seule fois au test. Hypothèses de démonstration : une offre de fidélisation coûte 10 $, un client perdu coûte 200 $, et l'offre retient 100 % des clients signalés qui allaient partir.

| Stratégie (test, 374 clients partis) | Clients signalés | Partis ratés | Recall | Précision | Coût |
|---|---|---|---|---|---|
| Aucun client signalé | 0 | 374 | 0 | | 74 800 $ |
| Seuil 0,5 | 308 | 170 | 0,545 | 0,662 | 37 080 $ |
| Seuil choisi sur l'entraînement | 1 048 | 5 | 0,987 | 0,352 | 11 480 $ |
| Contacter tout le monde (calcul de référence) | 1 409 | 0 | 1,0 | 0,265 | 14 090 $ |

Avec ces coûts, le seuil optimal est très bas (règle : coût de l'offre divisé par coût de la perte, soit environ 0,05), ce qui revient à contacter 74 % des clients. Le modèle fait économiser environ 18 % par rapport à contacter tout le monde, et non 70 %. **Les conclusions dépendent entièrement des hypothèses de coût et d'efficacité de l'offre.**

### 4.2 Ciblage avec une capacité limitée (jeu de test)

| Clients contactés (les plus risqués) | Partis captés | Précision | Lift |
|---|---|---|---|
| 5 % (70) | 15 % | 0,81 | 3,1 |
| 10 % (140) | 29 % | 0,77 | 2,9 |
| 20 % (281) | 52 % | 0,69 | 2,6 |
| 30 % (422) | 67 % | 0,60 | 2,2 |
| 50 % (704) | 89 % | 0,47 | 1,8 |

La précision marginale (part de partis parmi les clients ajoutés) baisse à chaque élargissement : 0,81 (0 à 5 %), 0,73, 0,60, 0,42, 0,28 (30 à 50 %) puis 0,06 (50 à 100 %). Un contact vaut le coup tant que précision marginale × taux de rétention × coût de la perte dépasse le coût de l'offre. Avec une offre à 10 $, une rétention de 30 % et une perte de 200 $, le critère est de 0,17 : on contacterait environ la moitié des clients les plus risqués. Avec une offre à 50 $, le critère monte à 0,83 et aucune tranche ne le dépasse : l'offre ne vaut pas le coup.
### 4.3 Réseau de neurones (PyTorch)

MLP 22 → 128 → 64 → 1 (ReLU), perte BCE avec logits, optimiseur Adam, 11 265 paramètres, entraînement par mini-lots de 64 avec arrêt anticipé sur un jeu de validation (20 % de l'entraînement).

| Variante | ROC-AUC (validation) | PR-AUC (validation) |
|---|---|---|
| Tout le jeu à chaque pas | 0,862 | 0,687 |
| Avec dropout (30 %) | 0,861 | 0,689 |
| Mini-lots (retenu) | 0,861 | 0,690 |
| Régression logistique (mêmes données) | 0,860 | 0,689 |

Sur le jeu de test : ROC-AUC 0,852 et PR-AUC 0,656, contre 0,855 et 0,673 pour XGBoost et 0,849 et 0,646 pour la régression logistique. **Le réseau n'apporte aucun gain**, ce qui n'est pas surprenant sur des données tabulaires de cette taille.
Observations : sans arrêt anticipé, la perte de validation remonte à partir de l'époque 99 environ alors que la perte d'apprentissage continue de baisser (surapprentissage). Le dropout n'a pas amélioré la validation. La comparaison désavantage légèrement le réseau (entraîné sur 80 % des données d'entraînement, sans recherche d'hyperparamètres).

### 4.4 Explicabilité (SHAP)

Valeurs SHAP calculées sur le jeu de test pour le XGBoost retenu. Variables les plus utilisées par le modèle (importance moyenne) : ancienneté (0,606), personnes à charge (0,467), contrat deux ans (0,406), fibre optique (0,356), contrat un an (0,203), absence d'internet (0,184) et chèque électronique (0,181). Les directions correspondent à l'exploration : une ancienneté élevée, un contrat long et des personnes à charge réduisent le risque prédit, la fibre et le chèque électronique l'augmentent.
SHAP explique ce que le modèle utilise pour prédire, **pas ce qui cause le départ**.

Exemple individuel : un client du jeu de test à environ 1 mois d'ancienneté, en fibre, chèque électronique et contrat mensuel obtient une probabilité de 0,91 (il est effectivement parti). Aucune variable ne réduit son risque. Seuls 24 % de son excès de risque viennent de variables actionnables (contrat, paiement, options).

### 4.5 Niveaux de risque et recommandations

Niveaux définis avec des seuils fixés sur l'entraînement (validation croisée), évalués sur le test :

| Niveau | Clients | Churn réel | Partis captés |
|---|---|---|---|
| Élevé (10 % les plus risqués) | 130 | 76,2 % | 26 % |
| Moyen (20 % suivants) | 312 | 51,3 % | 43 % |
| Faible (70 % restants) | 967 | 11,9 % | 31 % |

Le niveau « faible » contient tout de même 115 des 374 clients partis : il signifie « moins probable », pas « sans risque ».

Simulation d'offres sur les 20 % de clients les plus risqués du test (en changeant une information et en repassant le client dans le modèle) : le contrat de deux ans est l'offre la plus efficace pour 279 clients sur 282 (baisse moyenne de probabilité de 0,325), loin devant la sécurité en ligne (0,070), le paiement automatique (0,069) et l'assistance technique (0,059).
**Ces chiffres sont des hypothèses du modèle**, pas des effets mesurés d'une offre : les clients qui ont un contrat long l'ont choisi eux-mêmes, donc l'effet est probablement surestimé. Un essai pilote avec groupe témoin serait nécessaire.

## 5. Modèle sauvegardé

Le pipeline complet (préprocesseur et XGBoost réglé), le seuil retenu et la liste des colonnes d'entrée sont sauvegardés dans `models/churn_xgboost.joblib`. Sauvegarder le pipeline entier est indispensable : le préprocesseur contient les statistiques apprises sur l'entraînement, appliquées à tout nouveau client.

## 6. Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, Jupyter, scikit-learn, XGBoost, imbalanced-learn, joblib.
Prévus : PyTorch, SHAP, FastAPI, Pydantic, Streamlit, pytest.

## 7. Structure du dépôt

```
customer-churn-prediction/
├── data/
│   └── raw/                    # données non versionnées
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_preprocessing_feature_engineering.ipynb   # préparation, modèles, évaluation
│   └── 03_pytorch_deep_learning.ipynb               # à venir
├── models/
│   └── churn_xgboost.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

Les dossiers `src/`, `api/`, `dashboard/` et `tests/` seront ajoutés quand ils seront utiles.

## 8. Installation

```bash
git clone https://github.com/Atou-D10/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
# Windows : .venv\Scripts\activate    |    macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

Placer ensuite le fichier `Telco_customer_churn.xlsx` dans `data/raw/`, puis lancer `jupyter notebook` et exécuter les notebooks dans l'ordre.

Pour PyTorch (version CPU, suffisante pour ce jeu de données) :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 9. Limites

- **Associations, pas causes** : la fibre, le chèque électronique ou le contrat mensuel sont associés à plus de départs, y compris après contrôle d'une variable, mais ces données d'observation ne permettent pas d'établir une relation causale (variables absentes : qualité de service, concurrence, profil des clients).
- **Biais de survie** : les clients à 72 mois sont aussi ceux qui sont restés.
- **Pas de test statistique formel** : les comparaisons reposent sur les écarts-types des plis de validation croisée.
- **Coûts hypothétiques** : les montants (10 $, 200 $) et la rétention de 100 % de l'offre sont des hypothèses de démonstration, pas des données mesurées.
- **Précision marginale lue sur le test** : pour fixer une vraie politique, elle devrait être calculée sur les prédictions de validation croisée de l'entraînement.
- **Calibration non vérifiée** : les probabilités du modèle n'ont pas été contrôlées (un client à 4 % part-il vraiment 4 fois sur 100 ?).
- **Pas de découpage temporel** : le jeu de données ne fournit pas de dates, on ne sait pas comment le modèle se comporterait sur de futurs clients.
- **Un seul jeu de données**, issu d'un seul opérateur.

## 10. Feuille de route

- [x] Compréhension des données, exploration, nettoyage
- [x] Préparation (pipeline scikit-learn), feature engineering
- [x] Baseline, régression logistique, arbre, Random Forest, XGBoost
- [x] Évaluation (ROC-AUC, PR-AUC, matrice de confusion, seuil, coût métier, ciblage top-k)
- [x] Réglage des hyperparamètres, évaluation finale sur le test, sauvegarde du modèle
- [x] Réseau de neurones PyTorch (MLP) et comparaison avec les modèles classiques
- [x] Explicabilité avec SHAP
- [x] Recommandations de fidélisation fondées sur les résultats
- [ ] API FastAPI
- [ ] Dashboard Streamlit
- [ ] Tests de base (pytest)
- [ ] Pistes d'amélioration : vérifier la calibration, tester le modèle avec et sans `CLTV`, élargir la recherche d'hyperparamètres, tester MLflow

## 11. Auteur

Atou, étudiant en Master 2 Intelligence Artificielle et Data Science, développeur Full Stack.
GitHub : [github.com/Atou-D10](https://github.com/Atou-D10) · Portfolio : [atoudiagne-portfolio.netlify.app](https://atoudiagne-portfolio.netlify.app)