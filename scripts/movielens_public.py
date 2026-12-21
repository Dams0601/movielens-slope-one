"""Télécharge MovieLens ml-latest-small (GroupLens, public) et construit la matrice de notes.

Sorties dans data/public/ :
  ratings.npy  matrice utilisateurs x films (NaN = non observé), notes de 0,5 à 5
  genres.npy   matrice films x genres (0/1), même ordre de colonnes que ratings.npy
  genres.txt   noms des genres, un par ligne

    python scripts/movielens_public.py
"""
import csv
import io
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
OUT = Path(__file__).resolve().parent.parent / "data" / "public"
# Taille documentée de ml-latest-small (README de GroupLens) : sert de contrôle d'intégrité.
EXPECTED = {"ratings": 100836, "users": 610, "movies": 9742}


def download(url=URL, cache=OUT / "ml-latest-small.zip"):
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        except urllib.error.URLError as e:
            # Le serveur de GroupLens envoie une chaîne de certificats incomplète, que Python refuse sur certaines
            # machines. On retente sans vérification du certificat : le contenu est ensuite contrôlé dans build()
            # (nombres de notes, d'utilisateurs et de films documentés par GroupLens).
            if not isinstance(e.reason, ssl.SSLError):
                raise
            print("certificat de GroupLens non vérifiable : téléchargement sans vérification, contenu contrôlé ensuite")
            with urllib.request.urlopen(url, timeout=60, context=ssl._create_unverified_context()) as r:
                data = r.read()
        cache.write_bytes(data)
    return zipfile.ZipFile(cache)


def read_csv(z, name):
    with z.open(f"ml-latest-small/{name}") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))


def build(z, allow_other=False):
    ratings, movies = read_csv(z, "ratings.csv"), read_csv(z, "movies.csv")
    users = sorted({int(r["userId"]) for r in ratings})
    found = {"ratings": len(ratings), "users": len(users), "movies": len(movies)}
    if found != EXPECTED and not allow_other:
        raise ValueError(f"contenu inattendu : {found}, attendu {EXPECTED}")
    items = sorted({int(r["movieId"]) for r in ratings})        # seulement les films notés au moins une fois
    u_idx, i_idx = {u: k for k, u in enumerate(users)}, {i: k for k, i in enumerate(items)}

    R = np.full((len(users), len(items)), np.nan)
    for r in ratings:
        R[u_idx[int(r["userId"])], i_idx[int(r["movieId"])]] = float(r["rating"])

    names = sorted({g for m in movies for g in m["genres"].split("|") if g != "(no genres listed)"})
    g_idx = {g: k for k, g in enumerate(names)}
    G = np.zeros((len(items), len(names)), dtype=np.int8)
    for m in movies:
        i = i_idx.get(int(m["movieId"]))
        if i is not None:
            for g in m["genres"].split("|"):
                if g in g_idx:
                    G[i, g_idx[g]] = 1
    return R, G, names


def main():
    R, G, names = build(download())
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "ratings.npy", R)
    np.save(OUT / "genres.npy", G)
    (OUT / "genres.txt").write_text("\n".join(names) + "\n")
    obs = ~np.isnan(R)
    print(f"{R.shape[0]} utilisateurs x {R.shape[1]} films, {obs.sum()} notes, densité {obs.mean():.2%}, "
          f"{len(names)} genres -> {OUT}")


if __name__ == "__main__":
    main()
