# DataLab — Assignment 1 : complétion de matrice de notes

Groupe 7 — The Outliers (M2 IASD, Dauphine).

Matrice utilisateurs × films (MovieLens, 610 × 4980, ~1 % observée, notes de 0,5 à 5).
**Modèle final** : biais régularisés + *Weighted Slope One* (Lemire & Maclachlan, 2005) calculé sur les
résidus des biais et rétréci vers eux par λ. **Références** : biais seuls, et biais + ALS (méthode imposée).

## generate.py
Script évalué par la plateforme. Il prend en argument `--name` le fichier `.npy` à compléter et écrit la
matrice complète dans `output.npy` (même forme, sans NaN, valeurs continues dans [0,5 ; 5], non arrondies).
Les lignes de chargement et de sauvegarde marquées `## DO NOT CHANGE THIS LINE` ne doivent pas être modifiées.

    python3 generate.py --name ratings_train.npy

Durée : ~1,3 s sur `ratings_train.npy` (mesures plus bas).

## requirements.txt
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
      archive/                  # anciens notebooks, mf_gd.py et run_experiment.py (non maintenus)
    figures/                    # figures exportées par le notebook
    tests/
      test_slope_one.py         # pytest : version naïve, λ énorme, exemple jouet

## Données
Les fichiers `ratings_train.npy`, `ratings_test.npy` et `namesngenre.npy` ne sont pas versionnés. Les placer
à la racine du dépôt ou dans `data/` : `src.data.data_path()` cherche dans les deux.

## Lancer

    python3 generate.py --name ratings_train.npy          # ou --name data/ratings_train.npy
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
