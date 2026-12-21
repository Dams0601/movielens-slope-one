# Slope One adapté aux matrices très creuses : complétion de notes MovieLens

[![tests](https://github.com/Dams0601/movielens-slope-one/actions/workflows/tests.yml/badge.svg)](https://github.com/Dams0601/movielens-slope-one/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Prédire les notes manquantes d'une matrice utilisateurs × films **remplie à 1 %** (MovieLens, 610 × 4980).
Le *Slope One* du papier (Lemire & Maclachlan, 2005) s'effondre sur une matrice aussi creuse ; en le
calculant sur les **résidus d'une baseline de biais** (Koren, 2008) et en le **rétrécissant** vers elle,
on obtient le meilleur modèle de l'étude, devant l'ALS, en ~1 s et avec `numpy` seul.

| | RMSE test | |
|---|---|---|
| Biais régularisés | 0.8751 | référence |
| Biais + ALS (k = 50) | 0.8707 | méthode imposée |
| Weighted Slope One (papier) | 0.9258 | pire que les biais |
| **Slope One adapté** | **0.8678** | **gain significatif** vs ALS : IC 95 % bootstrap apparié [+0.0024, +0.0076] en MSE |

![RMSE par popularité des films](figures/popularity.png)

*Le Slope One du papier s'effondre sur les films notés 1 ou 2 fois (RMSE 1,15) ; la version adaptée reste
au niveau des biais, voire en dessous.*

**Ce que le projet montre**
- Une implémentation **from scratch et vectorisée** de Slope One (deux produits matriciels), validée contre
  une version naïve en boucles écrite directement à partir des formules (`tests/test_slope_one.py`).
- Un **protocole propre** : hyperparamètres choisis sur une validation, test utilisé une seule fois,
  bootstrap apparié, stabilité sur 3 graines, analyse par popularité, ablation des deux modifications.
- Une **analyse honnête des limites** (voir plus bas).

**Rapport** : [report/report.pdf](report/report.pdf) · **Slides** : [report/slides.pdf](report/slides.pdf) ·
**Notebook** : [notebooks/experiments.ipynb](notebooks/experiments.ipynb)

## Contexte et auteur
Projet du cours *DataLab* du M2 IASD (Université Paris Dauphine-PSL), réalisé au sein du groupe 7
(« The Outliers »). **Damien Roy** : conception de la méthode, code, expériences et rapport.

## Interface `generate.py`
Script évalué par la plateforme. Il prend en argument `--name` le fichier `.npy` à compléter et écrit la
matrice complète dans `output.npy` (même forme, sans NaN, valeurs continues dans [0,5 ; 5], non arrondies).
Les lignes de chargement et de sauvegarde marquées `## DO NOT CHANGE THIS LINE` ne doivent pas être modifiées.

    python3 generate.py --name ratings_train.npy

Durée : ~1,3 s sur `ratings_train.npy` (mesures plus bas).

## Dépendances
La plateforme exécute `pip install -r requirements.txt`. Seuls `numpy` (generate.py) et `matplotlib`
(notebook) sont nécessaires. Pour les tests et l'exécution du notebook en local : `pip install pytest nbconvert`.

## Structure

    generate.py                 # script de la plateforme (interface inchangée)
    requirements.txt
    src/
      config.py                 # TOUS les hyperparamètres finaux (generate.py et notebook)
      data.py                   # chargement, data_path(), split_observed()
      metrics.py                # rmse, round_ratings, accuracy
      baselines.py              # moyenne globale, biais régularisés, fit_baseline()
      als.py                    # ALS (factorisation par moindres carrés alternés)
      slope_one.py              # Slope One vectorisé : papier (basique, Weighted) et version adaptée
      knn_item.py               # k-NN item-item sur résidus (référence secondaire)
      evaluation.py             # bootstrap apparié, RMSE par popularité, chronométrage
    notebooks/
      experiments.ipynb         # notebook principal : toute l'étude
    figures/                    # figures exportées par le notebook
    report/                     # rapport et slides (LaTeX + PDF)
    tests/
      test_slope_one.py         # pytest : version naïve, λ énorme, exemple jouet
      test_core.py              # pytest : métriques, découpage, biais, ALS, generate.py de bout en bout

## Données
Sous-ensemble de MovieLens (*ml-latest-small*, GroupLens) fourni par le cours. Les fichiers
`ratings_train.npy`, `ratings_test.npy` et `namesngenre.npy` ne sont pas versionnés. Les placer
à la racine du dépôt ou dans `data/` : `src.data.data_path()` cherche dans les deux.

## Lancer

    python3 generate.py --name ratings_train.npy          # ou --name data/ratings_train.npy
    pip install -r requirements.txt pytest
    python -m pytest tests/
    jupyter nbconvert --to notebook --execute --inplace notebooks/experiments.ipynb   # ~2 min

## Méthode
Avec $b_{ui} = \mu + b_u + b_i$ (biais régularisés, λ_u = λ_i = 4, 10 itérations) et $n_{ij}$ le nombre
d'utilisateurs ayant noté les films i et j :

$$\hat r_{ui} = \mathrm{clip}\Big( b_{ui} + \frac{\sum_{j \in R(u)} n_{ij}\,(\mathrm{dev}_{ij} + r_{uj} - b_{uj})}{\sum_{j \in R(u)} n_{ij} + \lambda},\ 0{,}5,\ 5 \Big),
\qquad \mathrm{dev}_{ij} = \frac{1}{n_{ij}} \sum_{v} \big[(r_{vi} - b_{vi}) - (r_{vj} - b_{vj})\big]$$

avec λ = 200. Les écarts $\mathrm{dev}_{ij}$ et la pondération par $n_{ij}$ viennent du papier, la baseline
de Koren (2008) ; le calcul sur les résidus et le rétrécissement λ sont notre adaptation à une matrice très creuse.

## Résultats
Hyperparamètres choisis sur une validation (15 % du train, graine 0), modèles réentraînés sur tout le train,
test utilisé une seule fois (`notebooks/experiments.ipynb`, sections 6, 7 et 10).

| Méthode | RMSE val. | RMSE test | RMSE test arrondi | Accuracy test | Temps |
|---|---|---|---|---|---|
| Moyenne globale | 1.0258 | 1.0369 | 1.0369 | 12.9 % | 0.0 s |
| Biais | 0.8715 | 0.8751 | 0.8867 | 24.4 % | 0.3 s |
| Biais + ALS (k = 50, λ = 10) | 0.8697 | 0.8707 | 0.8837 | 24.8 % | 4.0 s |
| Slope One basique (papier) | 0.9533 | 0.9297 | 0.9410 | 23.9 % | 0.9 s |
| Weighted Slope One (papier) | 0.9484 | 0.9258 | 0.9380 | 24.3 % | 0.9 s |
| **Slope One adapté (final)** | **0.8675** | **0.8678** | 0.8802 | 24.8 % | 1.2 s |
| k-NN item-item (annexe) | — | 0.8705 | 0.8832 | 24.8 % | 3.7 s |

Bootstrap apparié sur le test (gain en MSE, IC 95 %) : Slope One adapté vs biais +0.0126 [+0.0105, +0.0148],
vs biais + ALS +0.0051 [+0.0024, +0.0076].

## Limites
- Les gains au-delà des biais (~0,007 de RMSE) sont du même ordre que la variation entre découpages.
- Les hyperparamètres sont réglés sur un seul découpage ; λ optimal dépend du volume de données
  (avec deux fois plus de notes, l'optimum passe de 200 à 800, cf. section 9 du notebook).
- Les genres des films ne sont pas utilisés : c'est la piste naturelle pour les films presque jamais notés.

## Références
- D. Lemire, A. Maclachlan. *Slope One Predictors for Online Rating-Based Collaborative Filtering.* SDM 2005.
- Y. Koren. *Factorization Meets the Neighborhood.* KDD 2008.

## Licence
MIT, voir [LICENSE](LICENSE).
