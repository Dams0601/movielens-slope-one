import numpy as np

from . import config


def fit_global_mean(R):
    """Moyenne des notes observées."""
    return np.nanmean(R)


def fit_biases(R, lam_u=10.0, lam_i=10.0, n_iters=1):
    """Estime mu, b_u et b_i, en alternant n_iters fois entre films et utilisateurs."""
    mask = ~np.isnan(R)
    mu = np.nanmean(R)
    b_u = np.zeros(R.shape[0])
    n_u, n_i = mask.sum(axis=1), mask.sum(axis=0)

    for _ in range(n_iters):
        resid = np.where(mask, R - mu - b_u[:, None], 0.0)
        b_i = np.divide(resid.sum(axis=0), lam_i + n_i,
                        out=np.zeros(R.shape[1]), where=(lam_i + n_i) > 0)
        resid = np.where(mask, R - mu - b_i[None, :], 0.0)
        b_u = np.divide(resid.sum(axis=1), lam_u + n_u,
                        out=np.zeros(R.shape[0]), where=(lam_u + n_u) > 0)

    return mu, b_u, b_i

def predict_biases(mu, b_u, b_i):
    """Matrice complète des prédictions mu + b_u + b_i, bornée entre 0.5 et 5."""
    pred = mu + b_u[:, None] + b_i[None, :]
    return np.clip(pred, 0.5, 5.0)


def fit_baseline(R):
    """Matrice des biais b_ui avec les hyperparamètres de config.py (à utiliser partout)."""
    mu, b_u, b_i = fit_biases(R, lam_u=config.LAM_U, lam_i=config.LAM_I, n_iters=config.BIAS_ITERS)
    return predict_biases(mu, b_u, b_i)
