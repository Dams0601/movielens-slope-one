"""Slope One (Lemire & Maclachlan, 2005), vectorisé sur toute la matrice.

Notations : M masque des notes observées, N[i, j] = n_ij nombre d'utilisateurs ayant
noté i et j, D[i, j] = dev_ij écart moyen (i − j) sur ces utilisateurs.

Variantes, toutes couvertes par SlopeOne(weighted, lam).fit(R, baseline).predict() :
- papier, basique     : weighted=False, baseline=None, lam=0
- papier, Weighted    : weighted=True,  baseline=None, lam=0
- adapté (le nôtre)   : weighted=True,  baseline=B (biais), lam > 0

Avec une baseline B, tout se calcule sur les résidus r − B et
    r̂_ui = B_ui + Σ_j w_ij (dev_ij + r_uj − B_uj) / (Σ_j w_ij + lam),
où j parcourt les films notés par u et w_ij = n_ij (pondéré) ou 1[n_ij > 0] (basique).
Sans baseline, lam rétrécit vers la moyenne globale mu :
    r̂_ui = (Σ_j w_ij (dev_ij + r_uj) + lam · mu) / (Σ_j w_ij + lam).
Sans aucune co-note (dénominateur nul), la prédiction est B_ui, ou mu sans baseline.
"""
import numpy as np

from . import config
from .baselines import fit_baseline


class SlopeOne:
    def __init__(self, weighted=True, lam=0.0):
        if lam < 0:
            raise ValueError("lam doit être >= 0")
        self.weighted, self.lam = weighted, float(lam)

    def fit(self, R, baseline=None, keep_counts=False):
        """R : notes (utilisateurs x films), NaN = non observé. baseline : None ou matrice B."""
        obs = ~np.isnan(R)
        M = obs.astype(np.float32)
        self.mu = float(np.nanmean(R))
        self.baseline = None if baseline is None else np.asarray(baseline, dtype=np.float32)
        target = 0.0 if baseline is None else self.baseline
        Res = np.where(obs, R - target, 0.0).astype(np.float32)   # résidus (ou notes), 0 hors observations

        N = M.T @ M                                  # n_ij
        np.fill_diagonal(N, 0.0)                     # un film n'est pas son propre voisin
        D = Res.T @ M                                # D[i, j] = Σ_{v ∈ U(i)∩U(j)} res_vi
        D -= D.T                                     # Σ (res_vi − res_vj)
        np.divide(D, N, out=D, where=N > 0)          # dev_ij
        D[N == 0] = 0.0

        W = N if self.weighted else (N > 0).astype(np.float32)
        D *= W                                       # W ∘ D, en place
        # Matrices symétriques/antisymétriques : W.T = W, (W ∘ D).T = −(W ∘ D)
        self.num = Res @ W + M @ D.T                 # Σ_j w_ij (res_uj + dev_ij)
        self.den = M @ W                             # Σ_j w_ij
        self.N = N if keep_counts else None
        return self

    def predict(self, lam=None):
        """Matrice complète des prédictions, bornée à [0.5, 5]. lam remplace celui du constructeur."""
        lam = self.lam if lam is None else float(lam)
        den = self.den + lam
        safe = den > 0
        if self.baseline is None:
            pred = np.divide(self.num + lam * self.mu, den, out=np.full_like(den, self.mu), where=safe)
        else:
            corr = np.divide(self.num, den, out=np.zeros_like(den), where=safe)
            pred = self.baseline + corr
        return np.clip(pred, 0.5, 5.0)


def predict_final(R):
    """Modèle final : biais + Weighted Slope One sur les résidus, rétréci par lam (config)."""
    model = SlopeOne(weighted=config.SLOPE_ONE_WEIGHTED, lam=config.SLOPE_ONE_LAM)
    return model.fit(R, baseline=fit_baseline(R)).predict().astype(np.float64)
