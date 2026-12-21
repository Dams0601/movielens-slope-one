"""Benchmark sur MovieLens ml-latest-small (public) : nos modèles contre la bibliothèque `surprise`.

Protocole, fixé avant de lancer :
- 5 découpages aléatoires (graines 0 à 4) : 20 % des notes en test, 80 % en entraînement ;
- AUCUN réglage sur ces données : nos modèles gardent les hyperparamètres de src/config.py (choisis sur les
  données du cours), les modèles de surprise gardent leurs réglages par défaut (KNNBaseline : item-item,
  similarité pearson_baseline, comme recommandé dans sa documentation). L'extension par genres a un seul
  hyperparamètre de plus, λ_g = 10, fixé a priori ;
- RMSE sur tout le test, et sur les notes de films rares (au plus 2 notes dans l'entraînement) ;
- écarts appariés par découpage avec Slope One adapté, IC de Student à 95 % (t = 2,776 pour 5 découpages).

    python scripts/movielens_public.py && python scripts/benchmark_public.py
Sorties : results/public/benchmark.csv (une ligne par modèle et découpage) et results/public/benchmark.md.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.als import als  # noqa: E402
from src.baselines import fit_baseline, predict_biases  # noqa: E402
from src.data import split_observed  # noqa: E402
from src.genres import fit_genre_biases  # noqa: E402
from src.slope_one import SlopeOne  # noqa: E402

DATA, OUT = ROOT / "data" / "public", ROOT / "results" / "public"
SEEDS = range(5)
TEST_FRAC = 0.2
LAM_G = 10.0
T_975 = 2.776            # quantile de Student à 4 degrés de liberté
REF = "Slope One adapté (nous)"


# ----------------------------------------------------------------------------- nos modèles

def ours(R_tr, G):
    B = fit_baseline(R_tr)
    out = {"Biais régularisés (nous)": B}
    P, Q, _ = als(np.where(np.isnan(R_tr), np.nan, R_tr - B), k=config.ALS_K, lam=config.ALS_LAM,
                  n_iters=config.ALS_ITERS, verbose=False)
    out["Biais + ALS (nous)"] = np.clip(B + P @ Q.T, 0.5, 5.0)
    out[REF] = SlopeOne(config.SLOPE_ONE_WEIGHTED, config.SLOPE_ONE_LAM).fit(R_tr, baseline=B).predict()
    mu, b_u, b_i, _ = fit_genre_biases(R_tr, G, config.LAM_U, config.LAM_I, LAM_G, config.BIAS_ITERS)
    BG = predict_biases(mu, b_u, b_i)
    out["Biais + genres (nous)"] = BG
    out["Slope One adapté + genres (nous)"] = (
        SlopeOne(config.SLOPE_ONE_WEIGHTED, config.SLOPE_ONE_LAM).fit(R_tr, baseline=BG).predict())
    return out


# ----------------------------------------------------------------------------- surprise

def surprise_models():
    from surprise import SVD, BaselineOnly, KNNBaseline, SVDpp
    return {
        "surprise BaselineOnly": lambda: BaselineOnly(verbose=False),
        "surprise SVD": lambda: SVD(random_state=0),
        "surprise SVD++": lambda: SVDpp(random_state=0),
        "surprise KNNBaseline (item)": lambda: KNNBaseline(sim_options={"name": "pearson_baseline",
                                                                        "user_based": False}, verbose=False),
    }


def surprise_predict(make, R_tr, cells):
    """Entraîne un modèle surprise sur les notes de R_tr et prédit les cases (u, i) demandées."""
    import pandas as pd
    from surprise import Dataset, Reader
    rows, cols = np.where(~np.isnan(R_tr))
    df = pd.DataFrame({"u": rows, "i": cols, "r": R_tr[rows, cols]})
    trainset = Dataset.load_from_df(df, Reader(rating_scale=(0.5, 5.0))).build_full_trainset()
    algo = make()
    algo.fit(trainset)
    return np.array([algo.predict(int(u), int(i)).est for u, i in zip(*cells)])


# ----------------------------------------------------------------------------- protocole

def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def main():
    R, G = np.load(DATA / "ratings.npy"), np.load(DATA / "genres.npy")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        R_tr, R_te = split_observed(R, frac=TEST_FRAC, seed=seed)
        cells = np.where(~np.isnan(R_te))
        truth = R_te[cells]
        rare = (~np.isnan(R_tr)).sum(axis=0)[cells[1]] <= 2
        preds = {}
        t0 = time.perf_counter()
        for name, P in ours(R_tr, G).items():
            preds[name] = P[cells]
        print(f"graine {seed} : nos modèles en {time.perf_counter() - t0:.0f} s", flush=True)
        for name, make in surprise_models().items():
            t0 = time.perf_counter()
            preds[name] = surprise_predict(make, R_tr, cells)
            print(f"graine {seed} : {name} en {time.perf_counter() - t0:.0f} s", flush=True)
        for name, p in preds.items():
            rows.append({"model": name, "seed": seed, "rmse": rmse(p, truth),
                         "rmse_rare": rmse(p[rare], truth[rare]), "n_test": len(truth), "n_rare": int(rare.sum()),
                         "mse_gain_vs_ref": float(np.mean((p - truth) ** 2 - (preds[REF] - truth) ** 2))})

    with open(OUT / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_markdown(rows, R)


def write_markdown(rows, R):
    names = list(dict.fromkeys(r["model"] for r in rows))
    by = {n: [r for r in rows if r["model"] == n] for n in names}
    order = sorted(names, key=lambda n: np.mean([r["rmse"] for r in by[n]]))
    obs = ~np.isnan(R)
    lines = [
        "# Benchmark public : MovieLens ml-latest-small",
        "",
        f"{R.shape[0]} utilisateurs × {R.shape[1]} films, {obs.sum()} notes (densité {obs.mean():.2%}). "
        f"5 découpages 80/20 (graines 0 à 4), aucun réglage sur ces données. "
        f"Films rares : au plus 2 notes dans l'entraînement ({by[REF][0]['n_rare']} notes de test sur "
        f"{by[REF][0]['n_test']} pour la graine 0). Produit par `scripts/benchmark_public.py`.",
        "",
        f"Δ MSE : écart apparié avec « {REF} » (positif = moins bon que lui), moyenne [IC 95 %].",
        "",
        "| modèle | RMSE test | RMSE films rares | Δ MSE vs Slope One adapté |",
        "|---|---|---|---|",
    ]
    for n in order:
        r = np.array([x["rmse"] for x in by[n]])
        rr = np.array([x["rmse_rare"] for x in by[n]])
        g = np.array([x["mse_gain_vs_ref"] for x in by[n]])
        half = T_975 * g.std(ddof=1) / np.sqrt(len(g))
        delta = "—" if n == REF else f"{g.mean():+.4f} [{g.mean() - half:+.4f} ; {g.mean() + half:+.4f}]"
        name = f"**{n}**" if n == REF else n
        lines.append(f"| {name} | {r.mean():.4f} ± {r.std(ddof=1):.4f} | {rr.mean():.4f} ± {rr.std(ddof=1):.4f} "
                     f"| {delta} |")
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
