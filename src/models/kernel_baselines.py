from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.scoring import prototypes


class RBFSupportClassifier:
    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "RBFSupportClassifier":
        self.x = x
        self.y = y
        self.ways = ways
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        d2 = np.sum((x[:, None, :] - self.x[None, :, :]) ** 2, axis=2)
        sim = np.exp(-self.gamma * d2)
        return np.vstack([sim[:, self.y == c].mean(axis=1) for c in range(self.ways)]).T


class RFFProto:
    def __init__(self, gamma: float = 1.0, dim: int = 64, seed: int = 0, logistic: bool = False):
        self.gamma = gamma
        self.dim = dim
        self.seed = seed
        self.logistic = logistic

    def _features(self, x: np.ndarray) -> np.ndarray:
        z = np.sqrt(2.0 / self.dim) * np.cos(x @ self.w + self.b)
        return z

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "RFFProto":
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(scale=np.sqrt(2 * self.gamma), size=(x.shape[1], self.dim))
        self.b = rng.uniform(0, 2 * np.pi, size=self.dim)
        self.ways = ways
        z = self._features(x)
        if self.logistic and len(np.unique(y)) > 1 and len(y) >= ways * 2:
            self.clf = LogisticRegression(max_iter=200, C=1.0, multi_class="auto")
            self.clf.fit(z, y)
            self.mu = None
        else:
            self.clf = None
            self.mu = prototypes(z, y, ways)
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        z = self._features(x)
        if self.clf is not None:
            return self.clf.decision_function(z)
        return -np.sum((z[:, None, :] - self.mu[None, :, :]) ** 2, axis=2)

