"""Tests des briques autres que Slope One : métriques, découpage, biais, ALS et generate.py."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.als import als  # noqa: E402
from src.baselines import fit_baseline, fit_biases, predict_biases  # noqa: E402
from src.data import split_observed  # noqa: E402
from src.metrics import accuracy, rmse, round_ratings  # noqa: E402


@pytest.fixture
def sparse_ratings():
    rng = np.random.default_rng(1)
    R = rng.integers(1, 11, size=(30, 20)) / 2.0
    R[rng.random(R.shape) < 0.7] = np.nan
    return R


# --- Métriques -------------------------------------------------------------

def test_rmse_ignores_unobserved():
    truth = np.array([[1.0, np.nan], [3.0, 5.0]])
    pred = np.array([[2.0, 100.0], [3.0, 3.0]])      # la case NaN ne doit pas compter
    assert rmse(y_pred=pred, y_true=truth) == pytest.approx(np.sqrt((1 + 0 + 4) / 3))


def test_round_ratings_half_points_and_bounds():
    x = np.array([0.1, 0.74, 0.76, 3.24, 3.26, 4.9, 7.0])
    np.testing.assert_array_equal(round_ratings(x), [0.5, 0.5, 1.0, 3.0, 3.5, 5.0, 5.0])


def test_accuracy_counts_exact_rounded_matches():
    truth = np.array([4.0, 3.5, np.nan, 1.0])
    pred = np.array([4.1, 3.0, 2.0, 1.2])            # justes après arrondi : 4.1 et 1.2
    assert accuracy(y_pred=pred, y_true=truth) == pytest.approx(2 / 3)


# --- Découpage train / validation -----------------------------------------

def test_split_is_a_partition_of_observed_entries(sparse_ratings):
    R = sparse_ratings
    R_tr, R_val = split_observed(R, frac=0.2, seed=0)
    obs, in_tr, in_val = ~np.isnan(R), ~np.isnan(R_tr), ~np.isnan(R_val)
    assert not (in_tr & in_val).any()                 # disjoints
    np.testing.assert_array_equal(in_tr | in_val, obs)  # rien de perdu, rien d'inventé
    np.testing.assert_array_equal(R_tr[in_tr], R[in_tr])
    np.testing.assert_array_equal(R_val[in_val], R[in_val])
    assert in_val.sum() == int(0.2 * obs.sum())


def test_split_is_reproducible_and_leaves_input_untouched(sparse_ratings):
    R = sparse_ratings
    R_copy = R.copy()
    a = split_observed(R, seed=3)
    b = split_observed(R, seed=3)
    c = split_observed(R, seed=4)
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(np.isnan(a[1]), np.isnan(c[1]))
    np.testing.assert_array_equal(R, R_copy)


# --- Biais régularisés ------------------------------------------------------

def test_biases_recover_additive_model_without_regularisation():
    mu, b_u, b_i = 3.0, np.array([0.5, -0.5, 0.0, 0.25]), np.array([0.4, -0.2, -0.2])
    b_u, b_i = b_u - b_u.mean(), b_i - b_i.mean()      # modèle identifiable : biais centrés
    R = mu + b_u[:, None] + b_i[None, :]                # matrice entièrement observée
    mu_hat, bu_hat, bi_hat = fit_biases(R, lam_u=0.0, lam_i=0.0, n_iters=50)
    np.testing.assert_allclose(predict_biases(mu_hat, bu_hat, bi_hat), R, atol=1e-8)


def test_huge_regularisation_shrinks_to_global_mean(sparse_ratings):
    mu, b_u, b_i = fit_biases(sparse_ratings, lam_u=1e12, lam_i=1e12, n_iters=5)
    np.testing.assert_allclose(b_u, 0.0, atol=1e-9)
    np.testing.assert_allclose(b_i, 0.0, atol=1e-9)
    assert mu == pytest.approx(np.nanmean(sparse_ratings))


def test_baseline_is_complete_and_bounded(sparse_ratings):
    B = fit_baseline(sparse_ratings)
    assert B.shape == sparse_ratings.shape
    assert np.isfinite(B).all() and B.min() >= 0.5 and B.max() <= 5.0


# --- ALS --------------------------------------------------------------------

def test_als_fits_low_rank_matrix():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(25, 2)) @ rng.normal(size=(2, 15))
    X[rng.random(X.shape) < 0.3] = np.nan
    _, _, history = als(X, k=2, lam=1e-3, n_iters=30, verbose=False)
    train_rmse = [tr for tr, _ in history]
    assert all(b <= a + 1e-8 for a, b in zip(train_rmse, train_rmse[1:]))  # ALS ne remonte jamais
    assert train_rmse[-1] < 1e-2


# --- generate.py de bout en bout -------------------------------------------

def test_generate_script_end_to_end(tmp_path, sparse_ratings):
    np.save(tmp_path / "ratings.npy", sparse_ratings)
    subprocess.run([sys.executable, str(ROOT / "generate.py"), "--name", "ratings.npy"],
                   cwd=tmp_path, check=True, capture_output=True,
                   env={"PYTHONPATH": str(ROOT), "PATH": ""})
    out = np.load(tmp_path / "output.npy")
    assert out.shape == sparse_ratings.shape
    assert not np.isnan(out).any()
    assert out.min() >= 0.5 and out.max() <= 5.0


# --- Biais informés par les genres ------------------------------------------

def test_genre_biases_without_genres_match_plain_biases(sparse_ratings):
    from src.genres import fit_genre_biases
    G = np.zeros((sparse_ratings.shape[1], 4))
    mu, b_u, b_i, prior = fit_genre_biases(sparse_ratings, G, lam_u=3.0, lam_i=5.0, n_iters=7)
    mu0, b_u0, b_i0 = fit_biases(sparse_ratings, lam_u=3.0, lam_i=5.0, n_iters=7)
    np.testing.assert_allclose(prior, 0.0)
    np.testing.assert_allclose(b_i, b_i0)
    np.testing.assert_allclose(b_u, b_u0)


def test_unrated_movie_gets_its_genre_prior():
    from src.genres import fit_genre_biases
    # films 0 et 1 : genre A, bien notés ; film 2 : genre B, mal noté ; film 3 : genre A, jamais noté
    R = np.array([[5.0, 5.0, 1.0, np.nan],
                  [4.5, 5.0, 1.5, np.nan],
                  [5.0, 4.5, 1.0, np.nan]])
    G = np.array([[1, 0], [1, 0], [0, 1], [1, 0]])
    _, _, b_i, prior = fit_genre_biases(R, G, lam_u=1.0, lam_i=1.0, lam_g=0.0, n_iters=20)
    assert prior[3] > 0.5                     # le genre A est apprécié
    assert b_i[3] == pytest.approx(prior[3])  # sans aucune note, b_i est exactement l'a priori
    _, _, b_i_plain = fit_biases(R, lam_u=1.0, lam_i=1.0, n_iters=20)
    assert b_i_plain[3] == 0.0                # alors que les biais classiques le ramènent à 0


# --- Réglage du benchmark public ---------------------------------------------

def test_tune_slope_one_picks_the_best_validation_lambda(sparse_ratings):
    sys.path.insert(0, str(ROOT / "scripts"))
    from benchmark_public import SlopeOne, tune_slope_one, val_rmse
    R_fit, R_val = split_observed(sparse_ratings, frac=0.2, seed=0)
    B = fit_baseline(R_fit)
    grid = [1, 10, 100, 1000]
    best = tune_slope_one(R_fit, R_val, B, grid)
    assert best in grid
    model = SlopeOne(True).fit(R_fit, baseline=B)
    scores = [val_rmse(model.predict(lam=lam), R_val) for lam in grid]
    assert val_rmse(model.predict(lam=best), R_val) == pytest.approx(min(scores))
