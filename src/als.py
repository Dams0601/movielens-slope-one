import numpy as np

from .metrics import rmse


def als(X, k=10, lam=10.0, n_iters=15, seed=0, X_val=None, verbose=True):
    """Factorisation X ~ P @ Q.T par moindres carrés alternés, sur les seules cases observées.

    X : matrice (utilisateurs x films), NaN = non observé.
    Renvoie P (n_users x k), Q (n_items x k) et l'historique des RMSE.
    """
    
    mask = ~np.isnan(X)
    n_users, n_items = X.shape
    rng = np.random.default_rng(seed)
    P = 0.1 * rng.standard_normal((n_users, k))
    Q = 0.1 * rng.standard_normal((n_items, k))
    X0 = np.where(mask, X, 0.0)
    reg = lam * np.eye(k)
    history = []

    for it in range(n_iters):
        # Étape 1 : mise à jour des utilisateurs, Q fixé
        for u in range(n_users):
            idx = mask[u]
            if idx.any():
                Qo = Q[idx]
                P[u] = np.linalg.solve(Qo.T @ Qo + reg, Qo.T @ X0[u, idx])
            else:
                P[u] = 0.0

        # Étape 2 : mise à jour des films, P fixé
        for i in range(n_items):
            idx = mask[:, i]
            if idx.any():
                Po = P[idx]
                Q[i] = np.linalg.solve(Po.T @ Po + reg, Po.T @ X0[idx, i])
            else:
                Q[i] = 0.0  # film sans note : aucune interaction prédite

        # Suivi de la convergence
        pred = P @ Q.T
        tr = rmse(y_true=X, y_pred=pred)
        va = rmse(y_true=X_val, y_pred=pred) if X_val is not None else None
        history.append((tr, va))
        if verbose:
            msg = f"it {it + 1:>2} | RMSE train : {tr:.4f}"
            if va is not None:
                msg += f" | RMSE val : {va:.4f}"
            print(msg)

    return P, Q, history