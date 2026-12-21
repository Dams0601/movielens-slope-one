# Slope One adapté aux matrices très creuses : complétion de notes MovieLens

[![tests](https://github.com/Dams0601/movielens-slope-one/actions/workflows/tests.yml/badge.svg)](https://github.com/Dams0601/movielens-slope-one/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **In English.** Predicting missing ratings in a MovieLens user × movie matrix that is **1 % observed**. The original *Slope One* (Lemire & Maclachlan, 2005) breaks down at this sparsity; computing it on the **residuals of regularised biases** (Koren, 2008) and **shrinking it towards them** gives the best model of the study (test RMSE 0.8678 vs 0.8707 for ALS, paired bootstrap 95 % CI excludes 0), in about 1 s with `numpy` only. The vectorised implementation is tested against a naive loop version. A reproducible benchmark on the public *ml-latest-small* dataset (1.7 % observed), against the `surprise` library and with nested validation tuning, is reported as is: there, tuned biases + ALS come first and Slope One only stays ahead of SVD, SVD++ and BaselineOnly ([results/public/benchmark.md](results/public/benchmark.md)).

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
- Un **benchmark reproductible sur données publiques** contre la bibliothèque `surprise`, rapporté tel quel
  (voir plus bas : sur ces données, l'ALS fait mieux, même après réglage des deux modèles).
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
      genres.py                 # extension : biais de films rétrécis vers l'a priori de leurs genres
    scripts/
      movielens_public.py       # télécharge ml-latest-small et construit la matrice + genres
      benchmark_public.py       # benchmark public contre surprise -> results/public/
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

## Benchmark public : MovieLens ml-latest-small contre `surprise`

Les données du cours ne sont pas publiques. Pour que n'importe qui puisse vérifier, `make public` télécharge
*ml-latest-small* (GroupLens, 610 × 9724, densité 1,70 %), puis compare nos modèles à ceux de `surprise` sur
5 découpages 80/20. **Aucun réglage sur ces données** : nos hyperparamètres sont ceux de `src/config.py`
(choisis sur les données du cours), ceux de `surprise` sont les réglages par défaut. Le benchmark tourne sur
GitHub Actions ([workflow](.github/workflows/benchmark.yml)), qui commite les résultats.

| modèle | RMSE test | RMSE films rares (≤ 2 notes) |
|---|---|---|
| Biais + ALS, réglé (nous) | **0,8481** ± 0,0049 | 0,9608 ± 0,0101 |
| Biais + ALS (nous) | 0,8498 ± 0,0050 | 0,9610 ± 0,0102 |
| `surprise` KNNBaseline (item) | 0,8534 ± 0,0029 | 0,9873 ± 0,0102 |
| Slope One adapté, réglé (nous) | 0,8556 ± 0,0040 | 0,9591 ± 0,0099 |
| Slope One adapté + genres (nous) | 0,8588 ± 0,0034 | 0,9709 ± 0,0085 |
| Slope One adapté (nous) | 0,8590 ± 0,0035 | 0,9719 ± 0,0092 |
| Biais régularisés (nous) | 0,8666 ± 0,0049 | 0,9621 ± 0,0091 |
| `surprise` SVD++ | 0,8694 ± 0,0042 | **0,9514** ± 0,0088 |
| `surprise` SVD | 0,8804 ± 0,0045 | 0,9650 ± 0,0116 |

« Réglé » : pour chaque découpage, λ de Slope One et (k, λ) de l'ALS sont choisis sur une validation tirée du
train (15 %, baseline ajustée sans elle), puis le modèle est réentraîné sur tout le train ; le test ne sert à
aucun choix. Sans cette mention, les hyperparamètres sont ceux du cours.

Tableau complet avec les écarts appariés : [results/public/benchmark.md](results/public/benchmark.md).

**Lecture.** Sur une matrice moins creuse (1,7 % au lieu de 1 %), **l'ALS sur les résidus des biais passe
devant Slope One adapté, avec ou sans réglage**. Régler Slope One aide nettement (0,8590 → 0,8556, Δ MSE
−0,0059, IC [−0,0072 ; −0,0046]) et la validation choisit λ = 800 sur 4 découpages sur 5 (400 sur le dernier),
exactement ce que prévoyait la section 9 du notebook : plus de données, λ plus grand. Mais l'ALS réglée
reste devant (0,8481), et KNNBaseline aussi. L'ALS choisit k = 100 à chaque fois, le bord de la grille : elle
pourrait encore gagner avec un k plus grand. Slope One adapté reste devant SVD, SVD++ et BaselineOnly de
`surprise`, et réglé, il fait mieux que les deux modèles de voisinage sur les films rares. Conclusion : l'avantage
de Slope One adapté tient à l'extrême parcimonie des données du cours ; dès que la matrice se remplit, une
factorisation reprend la tête.

**Extension : biais informés par les genres** ([src/genres.py](src/genres.py)). Un film peu noté a un biais
rétréci vers 0, donc il est prédit comme un film « moyen ». On le rétrécit plutôt vers le biais moyen de ses
genres (MAP d'un modèle hiérarchique gaussien). Gain faible et non significatif sur l'ensemble
(Δ MSE −0,0005, IC [−0,0010 ; +0,0001]), un peu plus net sur les films rares (0,9719 → 0,9709 avec Slope One,
0,9621 → 0,9607 avec les biais) : les genres seuls portent peu d'information sur la note.

## Limites
- Les gains au-delà des biais (~0,007 de RMSE) sont du même ordre que la variation entre découpages.
- Les hyperparamètres sont réglés sur un seul découpage ; λ optimal dépend du volume de données
  (avec deux fois plus de notes, l'optimum passe de 200 à 800, cf. section 9 du notebook).
- Les genres n'apportent qu'un gain faible sur les films rares (benchmark public ci-dessus) ; ils n'ont pas été
  testés sur les données du cours.

## Références
- D. Lemire, A. Maclachlan. *Slope One Predictors for Online Rating-Based Collaborative Filtering.* SDM 2005.
- Y. Koren. *Factorization Meets the Neighborhood.* KDD 2008.

## Licence
MIT, voir [LICENSE](LICENSE).
