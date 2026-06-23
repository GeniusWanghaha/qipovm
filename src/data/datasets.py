from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, eps, None)


def load_smoke_digits() -> tuple[np.ndarray, np.ndarray]:
    data = load_digits()
    x = data.data.astype(np.float64)
    x = x / 16.0
    x = l2_normalize(x)
    return x, data.target.astype(int)

