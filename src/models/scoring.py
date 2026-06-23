from __future__ import annotations

import numpy as np


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), eps, None)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def prototypes(x: np.ndarray, y: np.ndarray, ways: int) -> np.ndarray:
    return np.vstack([x[y == c].mean(axis=0) for c in range(ways)])


def svd_basis(x: np.ndarray, rank: int | str = "full", eps: float = 1e-10) -> np.ndarray:
    if len(x) == 0:
        raise ValueError("empty support class")
    centered = x
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    keep = np.sum(s > eps)
    if rank != "full":
        keep = min(keep, int(rank))
    keep = max(1, keep)
    return vt[:keep].T


def config_hash_for_method(method: str, params: dict) -> str:
    from src.utils.manifest import stable_hash

    return stable_hash({"method": method, "params": params})

