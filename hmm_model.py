import numpy as np
from data_utils import rating_to_index

N_SYMBOLS = 10


class HMMModel:
    """3 hidden mood states, ratings as observations, trained with Baum-Welch (NumPy)."""
    name = "HMM"

    def __init__(self, n_states=3, n_iter=30):
        self.K = n_states
        self.n_iter = n_iter

    def _init_params(self):
        values = (np.arange(N_SYMBOLS) + 1) / 2
        centers = np.linspace(2.0, 4.0, self.K)
        B = np.array([np.exp(-0.5 * ((values - c) / 0.8) ** 2) for c in centers])
        self.B = B / B.sum(axis=1, keepdims=True)
        stay = 0.8
        self.A = np.full((self.K, self.K), (1 - stay) / (self.K - 1))
        np.fill_diagonal(self.A, stay)
        self.pi = np.full(self.K, 1.0 / self.K)

    def _forward(self, obs):
        T = len(obs)
        alpha, c = np.zeros((T, self.K)), np.zeros(T)
        a = self.pi * self.B[:, obs[0]]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        return alpha, c

    def _backward(self, obs, c):
        beta = np.ones((len(obs), self.K))
        for t in range(len(obs) - 2, -1, -1):
            beta[t] = (self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]
        return beta

    def fit(self, train_seqs):
        seqs = [np.array([rating_to_index(r) for _, r in s]) for s in train_seqs.values()]
        self._init_params()
        eps = 1e-6
        for _ in range(self.n_iter):
            pi_n = np.zeros(self.K)
            A_n, A_d = np.zeros((self.K, self.K)), np.zeros(self.K)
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
            self.pi = (pi_n + eps) / (pi_n + eps).sum()
            self.A = (A_n + eps) / (A_d[:, None] + eps * self.K)
            self.A /= self.A.sum(axis=1, keepdims=True)
            self.B = (B_n + eps) / (B_n + eps).sum(axis=1, keepdims=True)
        self.state_mean = self.B @ ((np.arange(N_SYMBOLS) + 1) / 2)

    def predict(self, history, genre=None):
        if not history:
            dist = self.pi
        else:
            obs = np.array([rating_to_index(r) for _, r in history])
            dist = self._forward(obs)[0][-1] @ self.A
        return float(dist @ self.state_mean)

    def describe(self):
        order = np.argsort(self.state_mean)
        return "\n".join(f"  {lab}: mean rating {self.state_mean[s]:.2f}"
                         for lab, s in zip(["low", "medium", "high"], order))
