import argparse
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import GlobalMean, UserMean
from create_dataset import make_dataset
from data_utils import (N_TRAIN, DATA_PATH, load_data, user_sequences,
                        user_movie_ids, mae, rmse)
from dbn_model import DBNModel
from hmm_model import HMMModel
from hybrid_model import HybridModel
from kalman_model import KalmanModel

TOP_K = 5
LIKE_THRESHOLD = 4.0


def fit_models(train_seqs):
    simple = [GlobalMean(), UserMean()]
    parts = [HMMModel(), DBNModel(), KalmanModel()]
    for m in simple + parts:
        m.fit(train_seqs)
    hybrid = HybridModel(parts)
    hybrid.fit(train_seqs)
    return simple + parts + [hybrid]


def evaluate_data(data, seed=0):
    rng = np.random.default_rng(seed)
    seqs, ids = user_sequences(data), user_movie_ids(data)
    train_seqs = {u: s[:N_TRAIN] for u, s in seqs.items()}
    popularity = data[data.timestamp <= N_TRAIN].groupby("movie_id").rating.mean().to_dict()
    models = fit_models(train_seqs)

    actual, preds = [], {m.name: [] for m in models}
    prec = {m.name: [] for m in models}
    hit = {m.name: [] for m in models}
    for extra in ("Popularity", "Random"):
        prec[extra], hit[extra] = [], []

    for u, seq in seqs.items():
        # rating error: predict each test rating from the ratings before it
        for t in range(N_TRAIN, len(seq)):
            actual.append(seq[t][1])
            for m in models:
                preds[m.name].append(m.predict(seq[:t], seq[t][0]))

        # ranking: order the user's 15 later movies using only the first 35 ratings
        history = seq[:N_TRAIN]
        test_genres = [g for g, _ in seq[N_TRAIN:]]
        test_items = ids[u][N_TRAIN:]
        liked = np.array([r >= LIKE_THRESHOLD for _, r in seq[N_TRAIN:]])
        if not liked.any():
            continue
        pop = [popularity.get(i, 0.0) for i in test_items]
        orders = {}
        for m in models:
            s = [round(m.predict(history, g), 6) for g in test_genres]
            orders[m.name] = sorted(range(len(s)), key=lambda i: (s[i], pop[i]), reverse=True)
        orders["Popularity"] = sorted(range(len(pop)), key=lambda i: pop[i], reverse=True)
        orders["Random"] = list(rng.permutation(len(pop)))
        for name, order in orders.items():
            top = liked[order[:TOP_K]]
            prec[name].append(top.mean())
            hit[name].append(float(top.any()))

    rows = []
    for name in prec:
        row = {"Model": name, f"P@{TOP_K}": np.mean(prec[name]), f"Hit@{TOP_K}": np.mean(hit[name])}
        row["MAE"] = mae(actual, preds[name]) if name in preds else np.nan
        row["RMSE"] = rmse(actual, preds[name]) if name in preds else np.nan
        rows.append(row)
    cols = ["Model", "MAE", "RMSE", f"P@{TOP_K}", f"Hit@{TOP_K}"]
    return pd.DataFrame(rows)[cols], models


def run_single():
    data = load_data()
    res, models = evaluate_data(data)
    print(f"Test ratings per user: {len(data.timestamp.unique()) - N_TRAIN} | "
          f"liked = rating >= {LIKE_THRESHOLD}\n")
    print(res.round(4).to_string(index=False))
    print("\nHMM states:")
    print(next(m for m in models if m.name == "HMM").describe())
    hyb = next(m for m in models if m.name == "Hybrid")
    print("\nHybrid weights [bias, HMM, DBN, Kalman]:", np.round(hyb.w, 3))
    res.to_csv("results.csv", index=False)
    ax = res.dropna().set_index("Model")[["MAE", "RMSE"]].plot.bar(rot=20, figsize=(9, 5))
    ax.set_title("Rating prediction error (lower is better)")
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nSaved results.csv and results.png")


def run_multi(n_seeds):
    frames = []
    for i in range(n_seeds):
        seed = 42 + i
        print(f"seed {seed} ...", flush=True)
        res, _ = evaluate_data(make_dataset(seed), seed)
        res["seed"] = seed
        frames.append(res)
    all_res = pd.concat(frames)
    mean = all_res.groupby("Model", sort=False).mean(numeric_only=True).drop(columns="seed")
    std = all_res.groupby("Model", sort=False).std(numeric_only=True).drop(columns="seed")
    table = mean.round(4).astype(str) + " ± " + std.round(4).astype(str)
    table = table.replace("nan ± nan", "-")
    print(f"\nMean ± std over {n_seeds} seeds\n")
    print(table.to_string())
    all_res.to_csv("results_all_seeds.csv", index=False)
    table.to_csv("results_multi_seed.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ["MAE", f"P@{TOP_K}"]):
        sub = mean[col].dropna()
        ax.bar(sub.index, sub.values, yerr=std.loc[sub.index, col].values, capsize=4)
        ax.set_title(f"{col} (mean ± std, {n_seeds} seeds)")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig("results_multi_seed.png", dpi=150)
    print("\nSaved results_multi_seed.csv and results_multi_seed.png")


def recommend(user_id, top_n, model_name):
    data = load_data()
    seqs = user_sequences(data)
    if user_id not in seqs:
        sys.exit(f"User {user_id} not found (valid: {min(seqs)}-{max(seqs)})")
    models = {m.name: m for m in fit_models({u: s[:N_TRAIN] for u, s in seqs.items()})}
    if model_name not in models:
        sys.exit("Model must be one of: " + ", ".join(models))
    model = models[model_name]

    rated = set(data[data.user_id == user_id].movie_id)
    catalog = data.groupby(["movie_id", "movie_title", "genre"]).rating.mean().reset_index()
    catalog = catalog.rename(columns={"rating": "avg_rating"})
    cand = catalog[~catalog.movie_id.isin(rated)].copy()
    cand["predicted_rating"] = [model.predict(seqs[user_id], g) for g in cand.genre]
    cand["score"] = cand.predicted_rating.round(4)
    cand = cand.sort_values(["score", "avg_rating"], ascending=False).head(top_n)
    cand["predicted_rating"] = cand.predicted_rating.round(2)
    cand["avg_rating"] = cand.avg_rating.round(2)
    print(f"Top {top_n} for user {user_id} ({model_name}); ties broken by average rating\n")
    print(cand[["movie_id", "movie_title", "genre", "predicted_rating", "avg_rating"]]
          .to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="evaluate", choices=["evaluate", "recommend"])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--model", default="Kalman")
    a = p.parse_args()

    if not os.path.exists(DATA_PATH):
        subprocess.run([sys.executable, "create_dataset.py"], check=True)
    if a.command == "recommend":
        recommend(a.user, a.top, a.model)
    elif a.seeds > 1:
        run_multi(a.seeds)
    else:
        run_single()
