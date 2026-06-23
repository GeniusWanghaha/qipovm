from __future__ import annotations

import numpy as np


def sample_probabilities(probs: np.ndarray, shots: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probs = np.clip(probs, 0, None)
    probs = probs / probs.sum()
    return rng.multinomial(shots, probs) / shots

