"""
Dynamic Bayesian Network (discrete, 2 time slices).

Variables at time t:
  prev_bucket : rating bucket at t-1 (none / low / mid / high)   [previous slice]
  affinity    : how the user rated THIS genre so far, relative to their
                own average (unknown / dislikes / neutral / likes)
  bucket      : rating bucket at t (low / mid / high)            [to predict]

Structure : prev_bucket -> bucket <- affinity
CPT       : P(bucket | prev_bucket, affinity) learned by counting on the
            training data (Laplace smoothing).
Prediction: expected rating = sum_b P(b | evidence) * mean_rating(b)
"""
import numpy as np

LOW, MID, HIGH = 0, 1, 2
UNKNOWN, DISLIKES, NEUTRAL, LIKES = 0, 1, 2, 3
NONE_PREV = 3


def bucket(r):
    return LOW if r <= 2.5 else (MID if r <= 3.5 else HIGH)


def features(history, genre):
    prev = NONE_PREV if not history else bucket(history[-1][1])
    same = [r for g, r in history if g == genre]
    if not history or not same:
        aff = UNKNOWN
    else:
        diff = np.mean(same) - np.mean([r for _, r in history])
        aff = LIKES if diff > 0.4 else (DISLIKES if diff < -0.4 else NEUTRAL)
    return prev, aff


class DBNModel:
    name = "DBN"

    def fit(self, train_seqs, alpha=1.0):
        counts = np.full((4, 4, 3), alpha)          # Laplace smoothing
        sums, ns = np.zeros(3), np.zeros(3)
        for seq in train_seqs.values():
            for t in range(len(seq)):
                prev, aff = features(seq[:t], seq[t][0])
                b = bucket(seq[t][1])
                counts[prev, aff, b] += 1
                sums[b] += seq[t][1]
                ns[b] += 1
        self.cpt = counts / counts.sum(axis=2, keepdims=True)
        self.bucket_mean = sums / np.maximum(ns, 1)

    def predict(self, history, genre):
        prev, aff = features(history, genre)
        return float(self.cpt[prev, aff] @ self.bucket_mean)
