"""
main.py - Movie Recommendation System using HMM, DBN and Kalman Filtering

Usage:
  python main.py                 # create dataset (if missing) + evaluate all models
  python main.py evaluate        # compare models (MAE / RMSE) + save chart
  python main.py recommend --user 5 --top 5 --model Kalman
"""
import argparse
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from baselines import GlobalMean, UserMean
from data_utils import N_TRAIN, DATA_PATH, load_data, user_sequences, mae, rmse
from dbn_model import DBNModel
from hmm_model import HMMModel
from kalman_model import KalmanModel


def ensure_dataset():
    if not os.path.exists(DATA_PATH):
        subprocess.run([sys.executable, "create_dataset.py"], check=True)


def build_models(train_seqs):
    models = [GlobalMean(), UserMean(), HMMModel(), DBNModel(), KalmanModel()]
    for m in models:
        m.fit(train_seqs)
    return models


def evaluate():
    data = load_data()
    seqs = user_sequences(data)
    train_seqs = {u: s[:N_TRAIN] for u, s in seqs.items()}     # time-based split
    models = build_models(train_seqs)

    rows, preds = [], {m.name: [] for m in models}
    actual = []
    # walk-forward: predict rating t using ONLY ratings before t
    for u, seq in seqs.items():
        for t in range(N_TRAIN, len(seq)):
            history, (genre, true_r) = seq[:t], seq[t]
            actual.append(true_r)
            for m in models:
                preds[m.name].append(m.predict(history, genre))

    for m in models:
        rows.append({"Model": m.name,
                     "MAE": round(mae(actual, preds[m.name]), 4),
                     "RMSE": round(rmse(actual, preds[m.name]), 4)})
    results = pd.DataFrame(rows)

    print(f"Train ratings: first {N_TRAIN} per user | Test ratings: {len(actual)}\n")
    print(results.to_string(index=False))
    print("\nHMM hidden states learned from the data:")
    print(next(m for m in models if m.name == "HMM").describe())

    results.to_csv("results.csv", index=False)
    ax = results.set_index("Model")[["MAE", "RMSE"]].plot.bar(rot=20, figsize=(9, 5))
    ax.set_title("Rating prediction error on held-out (later) ratings - lower is better")
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nSaved results.csv and results.png")


def recommend(user_id, top_n, model_name):
    data = load_data()
    seqs = user_sequences(data)
    if user_id not in seqs:
        sys.exit(f"User {user_id} not found (valid: {min(seqs)}-{max(seqs)})")
    train_seqs = {u: s[:N_TRAIN] for u, s in seqs.items()}
    models = {m.name: m for m in build_models(train_seqs)}
    if model_name not in models:
        sys.exit(f"Model must be one of: {', '.join(models)}")
    model = models[model_name]

    history = seqs[user_id]                                   # everything known
    rated = set(data[data.user_id == user_id].movie_id)
    catalog = data.drop_duplicates("movie_id")[["movie_id", "movie_title", "genre"]]
    cand = catalog[~catalog.movie_id.isin(rated)].copy()
    cand["predicted_rating"] = [round(model.predict(history, g), 2) for g in cand.genre]
    cand = cand.sort_values("predicted_rating", ascending=False).head(top_n)

    print(f"Top {top_n} recommendations for user {user_id} using {model_name}:\n")
    print(cand.to_string(index=False))
    if model_name in ("HMM", "Baseline: global mean", "Baseline: user mean"):
        print("\nNote: this model ignores genre, so all movies get the same score.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="evaluate",
                   choices=["evaluate", "recommend"])
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--model", default="Kalman")
    a = p.parse_args()

    ensure_dataset()
    if a.command == "evaluate":
        evaluate()
    else:
        recommend(a.user, a.top, a.model)
