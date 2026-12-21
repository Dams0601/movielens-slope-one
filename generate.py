
import argparse

import numpy as np

from src.slope_one import predict_final

# Hyperparamètres : src/config.py (les mêmes que dans notebooks/experiments.ipynb)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate a completed ratings table.')
    parser.add_argument("--name", type=str, default="ratings_train.npy",
                      help="Name of the npy of the ratings table to complete")

    args = parser.parse_args()



    # Open Ratings table
    print('Ratings loading...')
    table = np.load(args.name) ## DO NOT CHANGE THIS LINE
    print('Ratings Loaded.')


    # Modèle : biais régularisés + Weighted Slope One sur les résidus, rétréci par lambda.
    # Sortie continue bornée à [0.5, 5], non arrondie (l'arrondi dégrade le RMSE).
    table = predict_final(table)



    # Save the completed table
    np.save("output.npy", table) ## DO NOT CHANGE THIS LINE
