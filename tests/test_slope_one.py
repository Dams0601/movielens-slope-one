import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.slope_one import SlopeOne  # noqa: E402


def naive_slope_one(R, weighted, baseline, lam):
    """Version en boucles, case par case, écrite directement à partir des formules."""
    n_users, n_items = R.shape
    obs = ~np.isnan(R)
    mu = np.nanmean(R)
    B = np.zeros_like(R) if baseline is None else baseline
    res = R - B
    pred = np.zeros_like(R)
    for u in range(n_users):
        for i in range(n_items):
            num = den = 0.0
            for j in range(n_items):
                if j == i or not obs[u, j]:
                    continue
                common = [v for v in range(n_users) if obs[v, i] and obs[v, j]]
                n_ij = len(common)
                if n_ij == 0:
                    continue
                dev = sum(res[v, i] - res[v, j] for v in common) / n_ij
                w = n_ij if weighted else 1.0
                num += w * (dev + res[u, j])
                den += w
            if baseline is None:
                pred[u, i] = (num + lam * mu) / (den + lam) if den + lam > 0 else mu
            else:
                pred[u, i] = B[u, i] + (num / (den + lam) if den + lam > 0 else 0.0)
    return np.clip(pred, 0.5, 5.0)


@pytest.fixture
def small():
    rng = np.random.default_rng(0)
    R = rng.integers(1, 11, size=(12, 9)) / 2.0
    R[rng.random(R.shape) < 0.6] = np.nan
    B = np.clip(np.nanmean(R) + rng.normal(0, 0.3, size=R.shape), 0.5, 5.0)
    return R, B


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("use_baseline", [False, True])
@pytest.mark.parametrize("lam", [0.0, 3.0])
def test_vectorised_matches_naive(small, weighted, use_baseline, lam):
    R, B = small
    baseline = B if use_baseline else None
    fast = SlopeOne(weighted=weighted, lam=lam).fit(R, baseline=baseline).predict()
    slow = naive_slope_one(R, weighted, baseline, lam)
    np.testing.assert_allclose(fast, slow, atol=1e-5)


def test_huge_lambda_gives_baseline(small):
    R, B = small
    pred = SlopeOne(weighted=True, lam=1e12).fit(R, baseline=B).predict()
    np.testing.assert_allclose(pred, B, atol=1e-6)


def test_no_coratings_falls_back():
    R = np.array([[4.0, np.nan], [np.nan, 2.0]])          # aucun utilisateur n'a noté les deux films
    B = np.array([[3.0, 3.5], [2.5, 2.0]])
    np.testing.assert_allclose(SlopeOne(lam=0).fit(R, baseline=B).predict(), B)
    np.testing.assert_allclose(SlopeOne(lam=0).fit(R).predict(), np.full(R.shape, 3.0))


def toy():
    # Lignes : Bob, Carla, Dan, Alice ; colonnes : Toy Story, Alien, Jumanji
    R = np.array([[5.0, 3.0, 4.0],
                  [4.0, np.nan, 4.5],
                  [np.nan, 2.0, 3.0],
                  [4.5, 3.0, np.nan]])
    mu, b_u, b_i = 3.5, np.array([0.5, 0.0, -0.5, 0.0]), np.array([0.5, -0.5, 0.0])
    return R, mu + b_u[:, None] + b_i[None, :]


@pytest.mark.parametrize("lam, expected", [(0.0, 4.125), (4.0, 3.8125)])
def test_toy_example(lam, expected):
    R, B = toy()
    pred = SlopeOne(weighted=True, lam=lam).fit(R, baseline=B).predict()
    assert pred[3, 2] == pytest.approx(expected, abs=1e-6)
