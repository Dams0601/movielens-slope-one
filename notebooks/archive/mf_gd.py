import numpy as np


def cost(R, M, I, U, lam, mu):
    c = (np.linalg.norm(M * (R - I @ U.T), 'fro')**2
         + lam * np.linalg.norm(I, 'fro')**2
         + mu * np.linalg.norm(U, 'fro')**2)
    return c

def partial_deriv_I(R, M, I, U, lam):
    E = M * (R - I @ U.T)
    return -2 * E @ U + 2*lam*I

def partial_deriv_U(R, M, I, U, mu):
    E = M * (R - I @ U.T)
    return -2 * E.T @ I + 2*mu*U

def next_step_I(R, M, I, U, lam, eta):
    return I - eta * partial_deriv_I(R, M, I, U, lam)

def next_step_U(R, M, I, U, mu, xhi):
    return U - xhi * partial_deriv_U(R, M, I, U, mu)

def gradient_descent(R, M, k, lam, mu, eta, xhi, n_iter=300, tol=1e-6, seed=0):
    n, m = R.shape
    rng = np.random.default_rng(seed)
    I = 0.1 * rng.standard_normal((n, k))
    U = 0.1 * rng.standard_normal((m, k))

    couts = [cost(R, M, I, U, lam, mu)]
    for _ in range(n_iter):
        I = next_step_I(R, M, I, U, lam, eta)
        U = next_step_U(R, M, I, U, mu, xhi)     # utilise le I déjà mis à jour

        couts.append(cost(R, M, I, U, lam, mu))
        if not np.isfinite(couts[-1]):
            break                                # divergence
        if abs(couts[-2] - couts[-1]) < tol * couts[-2]:
            break
    return I, U, couts


def outputs_gd(table, k=10, lam=1.0, mu=1.0, eta=1e-3, xhi=1e-3,
              n_iter=500, tol=1e-6, seed=0, centrer=False):
    """Prend un tableau de notes avec NaN pour les manquants et renvoie
    le tableau complet des notes prédites, borné à [0.5, 5]."""
    M = (~np.isnan(table)).astype(float)
    R = np.nan_to_num(table)
    moy = R.sum() / M.sum() if centrer else 0.0
    R = M * (R - moy)                     # 0 sur les entrées manquantes

    # Sécurité : si les pas divergent sur ces données, on les divise par 2
    with np.errstate(all="ignore"):
        for _ in range(10):
            I, U, cost = gradient_descent(R, M, k, lam, mu, eta, xhi, n_iter, tol, seed)
            if np.isfinite(cost[-1]) and cost[-1] <= cost[0]:
                break
            eta, xhi = eta / 2, xhi / 2
        else:
            raise RuntimeError("La descente de gradient diverge, même avec des pas réduits")

    return np.clip(moy + I @ U.T, 0.5, 5.0)