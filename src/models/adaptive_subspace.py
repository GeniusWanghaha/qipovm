from __future__ import annotations

import numpy as np

from src.models.scoring import svd_basis


class AdaptiveSubspace:
    def __init__(self, rank: int | str = "full"):
        self.rank = rank

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "AdaptiveSubspace":
        self.bases = [svd_basis(x[y == c], self.rank) for c in range(ways)]
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        scores = []
        for u in self.bases:
            proj = x @ u
            scores.append(np.sum(proj * proj, axis=1))
        return np.vstack(scores).T

