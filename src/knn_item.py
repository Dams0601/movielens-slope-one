import numpy as np


def item_similarities(E, beta=25.0):
    """Similarités entre films à partir des résidus E (utilisateurs x films, NaN = non observé).

    Corrélation des résidus sur les utilisateurs communs, rétrécie par n / (n + beta),
    où n est le nombre d'utilisateurs ayant noté les deux films.
    """
    M = (~np.isnan(E)).astype(np.float32)
    E0 = np.nan_to_num(E).astype(np.float32)

    num = E0.T @ E0                       # somme des produits des résidus
    sq = (E0 ** 2).T @ M                  # sq[i, j] = somme des e_ui^2 sur les utilisateurs communs
    den = np.sqrt(sq * sq.T)
    del sq
    S = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    del num, den

    n_common = M.T @ M                    # nombre d'utilisateurs communs
    shrink = np.divide(n_common, n_common + beta,
                       out=np.zeros_like(n_common), where=(n_common + beta) > 0)
    S *= shrink     # rétrécissement
    np.fill_diagonal(S, 0.0)
    return S


def predict_knn(E, S, k=30, reg=1.0):
    """Correction prédite pour chaque case : moyenne pondérée des résidus des k films
    les plus similaires notés par l'utilisateur, régularisée par reg."""
    n_users, n_items = E.shape
    pred = np.zeros((n_users, n_items), dtype=np.float32)
    for u in range(n_users):
        rated = np.where(~np.isnan(E[u]))[0]
        if len(rated) == 0:
            continue
        sims = S[:, rated]                                     # similarité de chaque film avec ceux notés par u
        kk = min(k, len(rated))
        top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]   # les k plus similaires
        s_top = np.maximum(np.take_along_axis(sims, top, axis=1), 0.0)
        e_top = E[u, rated][top]
        num = (s_top * e_top).sum(axis=1)
        den = s_top.sum(axis=1) + reg
        pred[u] = np.divide(num, den, out=np.zeros(n_items, dtype=np.float32), where=den > 0)
    return pred
