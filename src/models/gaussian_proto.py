from __future__ import annotations

import numpy as np


class GaussianProto:
    def __init__(self, shrinkage: float = 0.1):
        self.shrinkage = shrinkage

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "GaussianProto":
        self.means = []
        self.inv_covs = []
        dim = x.shape[1]
        global_var = float(np.var(x)) + 1e-6
        for c in range(ways):
            xc = x[y == c]
            mu = xc.mean(axis=0)
            if len(xc) > 1:
                cov = np.cov(xc, rowvar=False)
                if cov.ndim == 0:
                    cov = np.eye(dim) * float(cov)
            else:
                cov = np.zeros((dim, dim))
            cov = (1 - self.shrinkage) * cov + self.shrinkage * global_var * np.eye(dim)
            cov += 1e-5 * np.eye(dim)
            self.means.append(mu)
            self.inv_covs.append(np.linalg.pinv(cov))
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        cols = []
        for mu, inv_cov in zip(self.means, self.inv_covs):
            diff = x - mu
            cols.append(-np.einsum("ij,jk,ik->i", diff, inv_cov, diff))
        return np.vstack(cols).T


class LowRankBilinear:
    def __init__(self, rank: int | str = "full", ridge: float = 1e-3):
        self.rank = rank
        self.ridge = ridge

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "LowRankBilinear":
        from src.models.adaptive_subspace import AdaptiveSubspace

        self.subspace = AdaptiveSubspace(rank=self.rank).fit(x, y, ways)
        self.means = np.vstack([x[y == c].mean(axis=0) for c in range(ways)])
        return self

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.subspace.scores(x) + 0.1 * (x @ self.means.T)

