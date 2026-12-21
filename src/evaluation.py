"""Outils d'évaluation communs au notebook : métriques, bootstrap apparié, popularité, temps."""
import time

import numpy as np

from .metrics import accuracy, rmse, round_ratings

POP_BINS = (0, 1, 3, 6, 21, np.inf)
POP_LABELS = ("0", "1–2", "3–5", "6–20", "21+")


def evaluate(pred, truth):
    """RMSE, RMSE après arrondi au demi-point, et accuracy (notes arrondies exactes)."""
    return {"rmse": rmse(y_pred=pred, y_true=truth),
            "rmse_rounded": rmse(y_pred=round_ratings(pred), y_true=truth),
            "accuracy": float(accuracy(y_pred=pred, y_true=truth))}


def timed(fn, *args, **kwargs):
    """Exécute fn et renvoie (résultat, secondes écoulées)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def paired_bootstrap(pred_a, pred_b, truth, n_boot=2000, seed=0):
    """Gain moyen en MSE de B par rapport à A et IC à 95 % (> 0 : B meilleur)."""
    m = ~np.isnan(truth)
    diff = (pred_a[m] - truth[m]) ** 2 - (pred_b[m] - truth[m]) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def rmse_by_popularity(preds, R_fit, truth, bins=POP_BINS, labels=POP_LABELS):
    """RMSE de chaque modèle par tranche du nombre de notes du film dans R_fit.

    preds : {nom: matrice de prédictions}. Renvoie (counts, {nom: [RMSE par tranche]}).
    """
    n_fit = (~np.isnan(R_fit)).sum(axis=0)
    rows, cols = np.where(~np.isnan(truth))
    cnt, y = n_fit[cols], truth[rows, cols]
    counts, table = [], {name: [] for name in preds}
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (cnt >= lo) & (cnt < hi)
        counts.append(int(sel.sum()))
        for name, p in preds.items():
            err = p[rows[sel], cols[sel]] - y[sel]
            table[name].append(float(np.sqrt(np.mean(err ** 2))) if sel.any() else np.nan)
    return counts, table
