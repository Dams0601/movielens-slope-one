import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.baselines import fit_biases, predict_biases
from src.data import load_ratings, split_observed
from src.knn_item import item_similarities, predict_knn
from src.metrics import rmse
from src.mf_als import als

ROOT = Path(__file__).resolve().parent   # dossier qui contient run_experiment.py
DATA = ROOT / "data"

p = argparse.ArgumentParser(
    description="Une expérience A1 = une configuration = un dossier."
)
p.add_argument("--method", choices=["bias", "als", "knn"], required=True)
p.add_argument("--run-dir", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lam-u", type=float, default=4.0)
p.add_argument("--lam-i", type=float, default=4.0)
p.add_argument("--bias-iters", type=int, default=10)
p.add_argument("--k", type=int, default=10)  # rang (ALS) ou nombre de voisins (k-NN)
p.add_argument("--lam", type=float, default=20.0)  # régularisation ALS
p.add_argument("--reg", type=float, default=2.0)  # régularisation k-NN
p.add_argument("--beta", type=float, default=25.0)  # rétrécissement k-NN
args = p.parse_args()

root = Path(args.run_dir)
root.mkdir(parents=True, exist_ok=False)  # refuse d'écraser une expérience existante
(root / "config.json").write_text(json.dumps(vars(args), indent=2))

t0 = time.perf_counter()
train = load_ratings(DATA / "ratings_train.npy")
R_tr, R_val = split_observed(train, frac=0.15, seed=args.seed)

mu, b_u, b_i = fit_biases(
    R_tr, lam_u=args.lam_u, lam_i=args.lam_i, n_iters=args.bias_iters
)
pred = predict_biases(mu, b_u, b_i)
if args.method == "als":
    P, Q, _ = als(
        R_tr - pred, k=args.k, lam=args.lam, n_iters=15, seed=args.seed, verbose=False
    )
    pred = pred + P @ Q.T
elif args.method == "knn":
    E = R_tr - pred
    pred = pred + predict_knn(
        E, item_similarities(E, beta=args.beta), k=args.k, reg=args.reg
    )
pred = np.clip(pred, 0.5, 5.0)

summary = {
    "rmse_train": rmse(y_true=R_tr, y_pred=pred),
    "rmse_val": rmse(y_true=R_val, y_pred=pred),
    "seconds": time.perf_counter() - t0,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
