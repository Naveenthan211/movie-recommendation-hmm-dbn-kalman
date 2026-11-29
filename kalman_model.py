"""
Kalman Filter model.

State  : the user's hidden "true" rating level (a random walk).
Observe: noisy ratings.
Two-stage prediction:
  1. A user-level Kalman filter estimates the user's overall rating level.
  2. For the movie's genre, a second Kalman filter starts from that level
     (with prior uncertainty) and is updated with the user's ratings in that
     genre. Its posterior mean is the predicted rating.
"""
import numpy as np


def kalman_step(x, P, z, q, r):
    """One predict+update step of a 1-D Kalman filter."""
    P_pred = P + q                    # predict: uncertainty grows (random walk)
    K = P_pred / (P_pred + r)         # Kalman gain: how much to trust new rating
    x_new = x + K * (z - x)           # update estimate toward the observation
    P_new = (1 - K) * P_pred          # uncertainty shrinks
    return x_new, P_new


class KalmanModel:
    name = "Kalman"

    def __init__(self, q_level=0.02, q_genre=0.02, r=1.0, prior_var=1.0):
        self.q_level, self.q_genre = q_level, q_genre
        self.r, self.prior_var = r, prior_var
        self.global_mean = 3.0

    def fit(self, train_seqs):
        ratings = [r for s in train_seqs.values() for _, r in s]
        self.global_mean = float(np.mean(ratings))

    def predict(self, history, genre):
        # Stage 1: overall level of this user
        level, P = self.global_mean, 4.0
        for _, r in history:
            level, P = kalman_step(level, P, r, self.q_level, self.r)
        # Stage 2: genre-specific estimate starting from the level
        x, Pg = level, self.prior_var
        for g, r in history:
            if g == genre:
                x, Pg = kalman_step(x, Pg, r, self.q_genre, self.r)
        return float(np.clip(x, 0.5, 5.0))
