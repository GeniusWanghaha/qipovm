from __future__ import annotations

import numpy as np

from src.models.scoring import l2_normalize_rows, prototypes


class EuclideanProto:
    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "EuclideanProto":
        self.mu = prototypes(x, y, ways)
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        return -np.sum((x[:, None, :] - self.mu[None, :, :]) ** 2, axis=2)


class CosineProto:
    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "CosineProto":
        self.mu = l2_normalize_rows(prototypes(x, y, ways))
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        return l2_normalize_rows(x) @ self.mu.T


class FidelityProto(CosineProto):
    def scores(self, x: np.ndarray) -> np.ndarray:
        return np.square(super().scores(x))


class RandomHead:
    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "RandomHead":
        self.ways = ways
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed + len(x) + self.ways)
        return rng.random((len(x), self.ways))

