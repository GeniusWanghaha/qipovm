from __future__ import annotations

import numpy as np

from src.models.scoring import l2_normalize_rows, svd_basis


def inverse_sqrt_psd(a: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    w, v = np.linalg.eigh((a + a.T) / 2)
    w = np.clip(w, eps, None)
    return (v * (1.0 / np.sqrt(w))) @ v.T


class QIPOVMProto:
    def __init__(
        self,
        lambda_prior: float = 0.1,
        rank: int | str = "full",
        score: str = "g_max",
        eps: float = 1e-8,
        normalize: bool = True,
        random_subspace: bool = False,
        random_povm: bool = False,
        seed: int = 0,
        lambda_schedule: str = "fixed",
        k_shot: int | None = None,
        hybrid_beta: float = 1.0,
    ):
        self.lambda_prior = float(lambda_prior)
        self.rank = rank
        self.score = score
        self.eps = eps
        self.normalize = normalize
        self.random_subspace = random_subspace
        self.random_povm = random_povm
        self.seed = seed
        self.lambda_schedule = lambda_schedule
        self.k_shot = k_shot
        self.hybrid_beta = float(hybrid_beta)

    def fit(self, x: np.ndarray, y: np.ndarray, ways: int) -> "QIPOVMProto":
        x = l2_normalize_rows(x)
        self.ways = ways
        dim = x.shape[1]
        rng = np.random.default_rng(self.seed)
        p_mats = []
        for c in range(ways):
            if self.random_subspace or self.random_povm:
                r = min(dim, len(x[y == c]) if self.rank == "full" else int(self.rank))
                q, _ = np.linalg.qr(rng.normal(size=(dim, max(1, r))))
                u = q[:, : max(1, r)]
            else:
                u = svd_basis(x[y == c], self.rank)
            p = u @ u.T
            if self.random_povm:
                m = rng.normal(size=(dim, dim))
                p = m @ m.T
                p = p / np.trace(p)
            p_mats.append((p + p.T) / 2)
        self.projectors = p_mats
        self.lambda_eff = self._effective_lambda(p_mats)
        if not self.normalize:
            self.elements = p_mats
            self.e0 = np.eye(dim) * self.lambda_eff
            return self
        a = self.lambda_eff * np.eye(dim)
        for p in p_mats:
            a = a + p
        inv_sqrt = inverse_sqrt_psd(a, self.eps)
        self.elements = [(inv_sqrt @ p @ inv_sqrt + (inv_sqrt @ p @ inv_sqrt).T) / 2 for p in p_mats]
        e0 = inv_sqrt @ (self.lambda_eff * np.eye(dim)) @ inv_sqrt
        self.e0 = (e0 + e0.T) / 2
        return self

    def _effective_lambda(self, p_mats: list[np.ndarray]) -> float:
        lam = self.lambda_prior
        k = max(1, int(self.k_shot or 1))
        if self.lambda_schedule == "inv_k":
            lam = lam / k
        elif self.lambda_schedule == "inv_sqrt_k":
            lam = lam / np.sqrt(k)
        elif self.lambda_schedule == "by_rank":
            ranks = [np.linalg.matrix_rank(p, tol=1e-7) for p in p_mats]
            lam = lam / max(1.0, float(np.mean(ranks)))
        elif self.lambda_schedule in {"overlap_mul", "overlap_div"}:
            s = np.sum(p_mats, axis=0)
            denom = max(float(np.trace(s)), self.eps)
            overlap = max(float(np.trace(s @ s) / denom), self.eps)
            lam = lam * overlap if self.lambda_schedule == "overlap_mul" else lam / overlap
        return max(float(lam), 0.0)

    def scores(self, x: np.ndarray) -> np.ndarray:
        x = l2_normalize_rows(x)
        cols = []
        for e in self.elements:
            cols.append(np.einsum("ij,jk,ik->i", x, e, x))
        scores = np.vstack(cols).T
        return np.clip(scores, 0.0, None)

    def known_score(self, x: np.ndarray) -> np.ndarray:
        scores = self.scores(x)
        if self.score == "g_sum":
            return scores.sum(axis=1)
        if self.score == "g_margin":
            part = np.partition(scores, -2, axis=1)
            return part[:, -1] - part[:, -2]
        if self.score == "g_ratio":
            x = l2_normalize_rows(x)
            p0 = np.einsum("ij,jk,ik->i", x, self.e0, x)
            return scores.max(axis=1) / (self.eps + p0)
        return scores.max(axis=1)

    def projector_scores(self, x: np.ndarray) -> np.ndarray:
        x = l2_normalize_rows(x)
        cols = [np.einsum("ij,jk,ik->i", x, p, x) for p in self.projectors]
        return np.vstack(cols).T

    def completeness_error(self) -> float:
        total = self.e0.copy()
        for e in self.elements:
            total += e
        return float(np.linalg.norm(total - np.eye(total.shape[0]), ord="fro"))

    def min_eigenvalue(self) -> float:
        vals = []
        for e in [self.e0] + self.elements:
            vals.append(float(np.linalg.eigvalsh((e + e.T) / 2).min()))
        return min(vals)


class HybridProjectorQIPOVM(QIPOVMProto):
    def scores(self, x: np.ndarray) -> np.ndarray:
        q_scores = super().scores(x)
        p_scores = self.projector_scores(x)
        return self.hybrid_beta * q_scores + (1.0 - self.hybrid_beta) * p_scores
