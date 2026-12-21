from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def data_path(name):
    """Chemin d'un fichier .npy : à la racine du dépôt, sinon dans data/."""
    for path in (ROOT / name, ROOT / "data" / name):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} introuvable à la racine du dépôt ni dans data/")


def load_ratings(file_path, **kwargs):
    """Charge un fichier .npy. Matrice de notes (utilisateurs x films) et names"""
    return np.load(file_path, **kwargs)


def split_observed(R, frac=0.15, seed=0):
    """Sépare les entrées observées de la matrice R en deux ensembles : train et test.
    Les entrées observées sont celles qui ne sont pas égales à 0.
    """
    np.random.seed(seed)
    rows, cols = np.where(~np.isnan(R))
    n_values = int(frac * len(rows))
    idx = np.random.permutation(len(rows))[:n_values]

    R_train = R.copy()
    R_val = np.full_like(R, np.nan)
    R_val[rows[idx], cols[idx]] = R[rows[idx], cols[idx]]
    R_train[rows[idx], cols[idx]] = np.nan
    return R_train, R_val


