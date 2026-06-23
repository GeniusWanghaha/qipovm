from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.scoring import l2_normalize_rows, svd_basis


class BaseProjectorHead:
    def __init__(self, rank: int | str = "full"):
        self.rank = rank

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "BaseProjectorHead":
        x = l2_normalize_rows(x)
        self.bases = [svd_basis(x[y == c], self.rank) for c in range(ways)]
        self.ways = ways
        return self

    def raw_projector_scores(self, x: np.ndarray) -> np.ndarray:
        x = l2_normalize_rows(x)
        return np.vstack([np.sum((x @ u) ** 2, axis=1) for u in self.bases]).T

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.raw_projector_scores(x)

    def known_score(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x).max(axis=1)


class TemperatureProjector(BaseProjectorHead):
    def __init__(self, temperature: float = 1.0, rank: int | str = "full"):
        super().__init__(rank)
        self.temperature = float(temperature)

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.raw_projector_scores(x) / max(self.temperature, 1e-8)


class NormalizedProjectorMass(BaseProjectorHead):
    def scores(self, x: np.ndarray) -> np.ndarray:
        raw = self.raw_projector_scores(x)
        return raw / (1e-8 + raw.sum(axis=1, keepdims=True))

    def known_score(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x).max(axis=1)


class ProjectorUnknownPrior(BaseProjectorHead):
    def __init__(self, lambda_prior: float = 0.1, rank: int | str = "full"):
        super().__init__(rank)
        self.lambda_prior = float(lambda_prior)

    def known_score(self, x: np.ndarray) -> np.ndarray:
        raw = self.raw_projector_scores(x)
        return raw.max(axis=1) / (self.lambda_prior + raw.sum(axis=1) + 1e-8)


class RidgeProjector:
    def __init__(self, alpha: float = 0.1, rank: int | str = "full"):
        self.alpha = float(alpha)
        self.rank = rank

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "RidgeProjector":
        x = l2_normalize_rows(x)
        self.mats = []
        for c in range(ways):
            xc = x[y == c]
            _, s, vt = np.linalg.svd(xc, full_matrices=False)
            if self.rank != "full":
                keep = min(len(s), int(self.rank))
                s = s[:keep]
                vt = vt[:keep]
            weights = (s * s) / (s * s + self.alpha)
            u = vt.T
            self.mats.append((u * weights) @ u.T)
        self.ways = ways
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        x = l2_normalize_rows(x)
        return np.vstack([np.einsum("ij,jk,ik->i", x, m, x) for m in self.mats]).T

    def known_score(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x).max(axis=1)


def projector_features(raw: np.ndarray) -> np.ndarray:
    probs = raw / (raw.sum(axis=1, keepdims=True) + 1e-8)
    sorted_scores = np.sort(raw, axis=1)
    max_s = sorted_scores[:, -1]
    second = sorted_scores[:, -2] if raw.shape[1] > 1 else np.zeros(len(raw))
    margin = max_s - second
    entropy = -np.sum(probs * np.log(probs + 1e-8), axis=1)
    return np.vstack([max_s, raw.sum(axis=1), margin, entropy]).T


class LogisticProjectorCalibrator:
    def __init__(self):
        self.clf = LogisticRegression(max_iter=500, C=1.0)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogisticProjectorCalibrator":
        self.clf.fit(features, labels)
        return self

    def known_probability(self, raw_scores: np.ndarray) -> np.ndarray:
        feats = projector_features(raw_scores)
        return self.clf.predict_proba(feats)[:, 1]

