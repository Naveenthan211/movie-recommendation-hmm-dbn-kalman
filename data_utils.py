"""Shared helpers: loading, time-based split, metrics."""
import numpy as np
import pandas as pd

DATA_PATH = "dataset/movies_ratings.csv"
N_TRAIN = 35            # first 35 ratings of every user = training, last 15 = test


def load_data(path=DATA_PATH):
    return pd.read_csv(path).sort_values(["user_id", "timestamp"])


def user_sequences(data):
    """{user_id: [(genre, rating), ...]} in time order."""
    return {u: list(zip(g["genre"], g["rating"]))
            for u, g in data.groupby("user_id")}


def rating_to_index(r):
    """0.5..5.0 -> 0..9 (used by the HMM as a discrete symbol)."""
    return int(round(r * 2)) - 1


def mae(y, p):
    return float(np.mean(np.abs(np.array(y) - np.array(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.array(y) - np.array(p)) ** 2)))
