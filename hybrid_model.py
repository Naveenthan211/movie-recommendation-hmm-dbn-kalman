import numpy as np


class HybridModel:
    """Linear blend of HMM, DBN and Kalman predictions; weights fit on late training ratings."""
    name = "Hybrid"

    def __init__(self, parts, start=10):
        self.parts, self.start = parts, start

    def _x(self, history, genre):
        return [1.0] + [m.predict(history, genre) for m in self.parts]

    def fit(self, train_seqs):
        X, y = [], []
        for seq in train_seqs.values():
            for t in range(self.start, len(seq)):
                X.append(self._x(seq[:t], seq[t][0]))
                y.append(seq[t][1])
        self.w = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]

    def predict(self, history, genre):
        return float(np.clip(np.dot(self.w, self._x(history, genre)), 0.5, 5.0))
