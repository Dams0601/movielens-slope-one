# Benchmark public : MovieLens ml-latest-small

610 utilisateurs × 9724 films, 100836 notes (densité 1.70%). 5 découpages 80/20 (graines 0 à 4). Sans la mention « réglé », aucun réglage sur ces données ; « réglé » : hyperparamètres choisis sur une validation tirée du train, jamais sur le test. Films rares : au plus 2 notes dans l'entraînement (2048 notes de test sur 20167 pour la graine 0). Produit par `scripts/benchmark_public.py`.

Δ MSE : écart apparié avec « Slope One adapté (nous) » (positif = moins bon que lui), moyenne [IC 95 %].

| modèle | RMSE test | RMSE films rares | Δ MSE vs Slope One adapté |
|---|---|---|---|
| Biais + ALS réglé (nous) | 0.8481 ± 0.0049 | 0.9608 ± 0.0101 | -0.0187 [-0.0224 ; -0.0150] |
| Biais + ALS (nous) | 0.8498 ± 0.0050 | 0.9610 ± 0.0102 | -0.0158 [-0.0198 ; -0.0117] |
| surprise KNNBaseline (item) | 0.8534 ± 0.0029 | 0.9873 ± 0.0102 | -0.0097 [-0.0120 ; -0.0073] |
| Slope One adapté réglé (nous) | 0.8556 ± 0.0040 | 0.9591 ± 0.0099 | -0.0059 [-0.0072 ; -0.0046] |
| Slope One adapté + genres (nous) | 0.8588 ± 0.0034 | 0.9709 ± 0.0085 | -0.0005 [-0.0010 ; +0.0001] |
| **Slope One adapté (nous)** | 0.8590 ± 0.0035 | 0.9719 ± 0.0092 | — |
| Biais + genres (nous) | 0.8661 ± 0.0049 | 0.9607 ± 0.0088 | +0.0122 [+0.0084 ; +0.0161] |
| Biais régularisés (nous) | 0.8666 ± 0.0049 | 0.9621 ± 0.0091 | +0.0131 [+0.0093 ; +0.0168] |
| surprise SVD++ | 0.8694 ± 0.0042 | 0.9514 ± 0.0088 | +0.0180 [+0.0141 ; +0.0218] |
| surprise BaselineOnly | 0.8739 ± 0.0053 | 0.9662 ± 0.0102 | +0.0258 [+0.0215 ; +0.0301] |
| surprise SVD | 0.8804 ± 0.0045 | 0.9650 ± 0.0116 | +0.0371 [+0.0335 ; +0.0407] |

Hyperparamètres choisis sur la validation, par découpage :

| graine | λ Slope One | k ALS | λ ALS |
|---|---|---|---|
| 0 | 800 | 100 | 10 |
| 1 | 400 | 100 | 10 |
| 2 | 800 | 100 | 10 |
| 3 | 800 | 100 | 10 |
| 4 | 800 | 100 | 10 |
