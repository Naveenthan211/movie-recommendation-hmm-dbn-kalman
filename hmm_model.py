"""
Hidden Markov Model - implemented from scratch with NumPy (no hmmlearn needed).

Hidden states : 3 mood states (low / medium / high rating mood).
Observations  : the rating (10 discrete values: 0.5 ... 5.0).
Training      : Baum-Welch (EM) with scaled forward-backward on all users'
                training sequences.
Prediction    : filter the hidden state from the user's history (forward
                algorithm), move one step with the transition matrix, then
                take the expected rating.
NOTE: this HMM sees only the rating sequence, NOT the genre, so it predicts
the same value for every movie (it models the user's mood, not which movie
they like).
"""
import numpy as np
from data_utils import rating_to_index

N_SYMBOLS = 10


class HMMModel:
    name = "HMM"

    def __init__(self, n_states=3, n_iter=30):
        self.K = n_states
        self.n_iter = n_iter

    # ---------- initial guess: states start as low / medium / high ----------
    def _init_params(self):
        values = (np.arange(N_SYMBOLS) + 1) / 2
        centers = np.linspace(2.0, 4.0, self.K)
        B = np.array([np.exp(-0.5 * ((values - c) / 0.8) ** 2) for c in centers])
        self.B = B / B.sum(axis=1, keepdims=True)          # emission probs
        stay = 0.8                                          # sticky moods
        self.A = np.full((self.K, self.K), (1 - stay) / (self.K - 1))
        np.fill_diagonal(self.A, stay)                      # transition probs
        self.pi = np.full(self.K, 1.0 / self.K)             # start probs

    # ---------- scaled forward / backward ----------
    def _forward(self, obs):
        T = len(obs)
        alpha, c = np.zeros((T, self.K)), np.zeros(T)
        a = self.pi * self.B[:, obs[0]]
        c[0] = a.sum(); alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]
            c[t] = a.sum(); alpha[t] = a / c[t]
        return alpha, c

    def _backward(self, obs, c):
        T = len(obs)
        beta = np.ones((T, self.K))
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
        return beta

    # ---------- Baum-Welch ----------
    def fit(self, train_seqs):
        seqs = [np.array([rating_to_index(r) for _, r in s]) for s in train_seqs.values()]
        self._init_params()
        for _ in range(self.n_iter):
            pi_n = np.zeros(self.K)
            A_n = np.zeros((self.K, self.K)); A_d = np.zeros(self.K)
            B_n = np.zeros((self.K, N_SYMBOLS))
            for obs in seqs:
                alpha, c = self._forward(obs)
                beta = self._backward(obs, c)
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True)
                pi_n += gamma[0]
                for t in range(len(obs) - 1):
                    xi = alpha[t][:, None] * self.A * (self.B[:, obs[t + 1]] * beta[t + 1])[None, :]
                    A_n += xi / xi.sum()
                A_d += gamma[:-1].sum(axis=0)
                for k in range(N_SYMBOLS):
                    B_n[:, k] += gamma[obs == k].sum(axis=0)
            eps = 1e-6
            self.pi = (pi_n + eps) / (pi_n + eps).sum()
            self.A = (A_n + eps) / (A_d[:, None] + eps * self.K)
            self.A /= self.A.sum(axis=1, keepdims=True)
            self.B = (B_n + eps) / (B_n + eps).sum(axis=1, keepdims=True)
        values = (np.arange(N_SYMBOLS) + 1) / 2
        self.state_mean = self.B @ values          # expected rating per state

    # ---------- prediction ----------
    def predict(self, history, genre=None):
        if len(history) == 0:
            state_dist = self.pi
        else:
            obs = np.array([rating_to_index(r) for _, r in history])
            alpha, _ = self._forward(obs)
            state_dist = alpha[-1] @ self.A        # next-step state distribution
        return float(state_dist @ self.state_mean)

    def describe(self):
        order = np.argsort(self.state_mean)
        labels = ["low", "medium", "high"]
        return "\n".join(f"  state '{lab}': mean rating {self.state_mean[s]:.2f}"
                         for lab, s in zip(labels, order))
