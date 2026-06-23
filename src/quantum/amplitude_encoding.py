from __future__ import annotations

import numpy as np


def pad_to_power_of_two(x: np.ndarray) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(x.shape[-1])))
    if n == x.shape[-1]:
        return x
    pad = [(0, 0)] * x.ndim
    pad[-1] = (0, n - x.shape[-1])
    return np.pad(x, pad)


def amplitude_encode(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = pad_to_power_of_two(np.asarray(x, dtype=float))
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), eps, None)

