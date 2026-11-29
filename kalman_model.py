import numpy as np


def kalman_step(x, P, z, q, r):
    P_pred = P + q
    K = P_pred / (P_pred + r)
    return x + K * (z - x), (1 - K) * P_pred


class KalmanModel:
    """Overall rating level per user, then a per-genre filter started from that level."""
    name = "Kalman"

    def __init__(self, q_level=0.02, q_genre=0.02, r=1.0, prior_var=1.0):
        self.q_level, self.q_genre, self.r, self.prior_var = q_level, q_genre, r, prior_var
        self.global_mean = 3.0

    def fit(self, train_seqs):
        self.global_mean = float(np.mean([r for s in train_seqs.values() for _, r in s]))

    def predict(self, history, genre):
        level, P = self.global_mean, 4.0
        for _, r in history:
            level, P = kalman_step(level, P, r, self.q_level, self.r)
        x, Pg = level, self.prior_var
        for g, r in history:
            if g == genre:
                x, Pg = kalman_step(x, Pg, r, self.q_genre, self.r)
        return float(np.clip(x, 0.5, 5.0))
