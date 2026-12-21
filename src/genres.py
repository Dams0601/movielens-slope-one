"""Biais de films informés par les genres : une piste pour les films presque jamais notés.

Avec les biais régularisés classiques, un film noté n_i fois reçoit
    b_i = Σ_u (r_ui − μ − b_u) / (λ_i + n_i),
donc un film jamais noté a b_i = 0 : il est prédit comme un film « moyen ».
Ici, on rétrécit b_i vers un a priori p_i tiré de ses genres plutôt que vers 0 :
    θ_k = Σ_{i ∈ k} Σ_u (r_ui − μ − b_u) / (λ_g + n_k)      (biais moyen du genre k, lui-même rétréci vers 0)
    p_i = moyenne des θ_k sur les genres de i               (0 si le film n'a aucun genre)
    b_i = (Σ_u (r_ui − μ − b_u) + λ_i p_i) / (λ_i + n_i)
C'est le MAP d'un modèle hiérarchique gaussien b_i ~ N(p_i, σ²/λ_i). Quand n_i est grand, les données
dominent et b_i est inchangé ; quand n_i est petit, b_i se rapproche de p_i au lieu de 0.
"""
import numpy as np


def fit_genre_biases(R, G, lam_u=4.0, lam_i=4.0, lam_g=10.0, n_iters=10):
    """R : notes (utilisateurs x films, NaN = non observé). G : genres (films x genres, 0/1).

    Renvoie mu, b_u, b_i et l'a priori p_i. Avec G nul, identique à baselines.fit_biases.
    """
    mask = ~np.isnan(R)
    G = np.asarray(G, dtype=float)
    mu = np.nanmean(R)
    n_u, n_i = mask.sum(axis=1), mask.sum(axis=0)
    n_genres = G.sum(axis=1)
    b_u = np.zeros(R.shape[0])
    prior = np.zeros(R.shape[1])

    for _ in range(n_iters):
        resid = np.where(mask, R - mu - b_u[:, None], 0.0)
        s_i = resid.sum(axis=0)                                  # Σ_u (r_ui − μ − b_u), par film
        theta = (G.T @ s_i) / (lam_g + G.T @ n_i)                 # biais rétréci de chaque genre
        prior = np.divide(G @ theta, n_genres, out=np.zeros(R.shape[1]), where=n_genres > 0)
        b_i = np.divide(s_i + lam_i * prior, lam_i + n_i,
                        out=np.zeros(R.shape[1]), where=(lam_i + n_i) > 0)
        resid = np.where(mask, R - mu - b_i[None, :], 0.0)
        b_u = np.divide(resid.sum(axis=1), lam_u + n_u,
                        out=np.zeros(R.shape[0]), where=(lam_u + n_u) > 0)

    return mu, b_u, b_i, prior
