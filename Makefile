.PHONY: install test lint reproduce public

install:            ## dépendances exactes testées
	pip install -r requirements-lock.txt

test:               ## 22 tests, < 1 s
	python -m pytest -q

lint:
	ruff check .

reproduce:          ## toute l'étude sur les données du cours (ratings_*.npy à la racine ou dans data/)
	python generate.py --name $$(python -c "from src.data import data_path; print(data_path('ratings_train.npy'))")
	jupyter nbconvert --to notebook --execute --inplace notebooks/experiments.ipynb

public:             ## benchmark sur MovieLens ml-latest-small, téléchargé (public)
	python scripts/movielens_public.py
	python scripts/benchmark_public.py
