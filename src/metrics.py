import numpy as np


def rmse(y_pred, y_true):
    """Calcul de l'erreur quadratique moyenne (RMSE) entre les valeurs réelles et prédites."""
    mask = ~np.isnan(y_true) # Trouver les indices dont les valeurs sont != de NaN
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def round_ratings(y_pred):
    """Arrondit au demi-point le plus proche et borne entre 0.5 et 5."""
    rounded = np.round(y_pred * 2) / 2
    return np.clip(rounded, 0.5, 5)


def accuracy(y_pred, y_true):
    """Calcul de la précision entre les valeurs réelles et prédites après arrondi."""
    y_pred_rounded = round_ratings(y_pred)
    mask = ~np.isnan(y_true)
    return np.mean(y_true[mask] == y_pred_rounded[mask])

