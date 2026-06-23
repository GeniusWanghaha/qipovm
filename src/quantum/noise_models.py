from __future__ import annotations

import numpy as np


def depolarize_probs(probs: np.ndarray, noise: float) -> np.ndarray:
    uniform = np.ones_like(probs) / len(probs)
    return (1 - noise) * probs + noise * uniform

