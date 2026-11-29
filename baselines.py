"""Simple baselines so the three models have something to be compared with."""
import numpy as np


class GlobalMean:
    name = "Baseline: global mean"
    def fit(self, train_seqs):
        self.m = float(np.mean([r for s in train_seqs.values() for _, r in s]))
    def predict(self, history, genre):
        return self.m


class UserMean:
    name = "Baseline: user mean"
    def fit(self, train_seqs):
        self.m = float(np.mean([r for s in train_seqs.values() for _, r in s]))
    def predict(self, history, genre):
        return float(np.mean([r for _, r in history])) if history else self.m
