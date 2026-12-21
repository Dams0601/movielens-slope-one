"""Hyperparamètres finaux, lus par generate.py ET par notebooks/experiments.ipynb.

Toute valeur choisie dans le notebook doit être reportée ici : le notebook vérifie
par des assert que ce qu'il sélectionne sur la validation coïncide avec ce fichier.
"""

# Protocole
from tkinter import FALSE


VAL_FRAC = 0.15          # part des notes du train mise de côté pour la validation
SEED = 0                 # graine du découpage train / validation

# Biais régularisés b_ui = mu + b_u + b_i
LAM_U = 4.0
LAM_I = 4.0
BIAS_ITERS = 10

# Slope One adapté (modèle final, celui de generate.py)
SLOPE_ONE_WEIGHTED = True
SLOPE_ONE_LAM_GRID = [0, 50, 100, 200, 400, 800, 1600]
SLOPE_ONE_LAM = 200.0

# ALS sur les résidus des biais (seconde référence)
ALS_K = 50
ALS_LAM = 10.0
ALS_ITERS = 15

# k-NN item-item sur les résidus (référence secondaire, annexe)
KNN_K = 10
KNN_REG = 2.0
KNN_BETA = 25.0
