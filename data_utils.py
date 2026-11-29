import numpy as np
import pandas as pd

DATA_PATH = "dataset/movies_ratings.csv"
N_TRAIN = 35


def load_data(path=DATA_PATH):
    return pd.read_csv(path).sort_values(["user_id", "timestamp"])


def user_sequences(data):
    return {u: list(zip(g["genre"], g["rating"])) for u, g in data.groupby("user_id")}


def user_movie_ids(data):
    return {u: list(g["movie_id"]) for u, g in data.groupby("user_id")}


def rating_to_index(r):
    return int(round(r * 2)) - 1


def mae(y, p):
    return float(np.mean(np.abs(np.array(y) - np.array(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.array(y) - np.array(p)) ** 2)))
