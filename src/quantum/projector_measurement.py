from __future__ import annotations

import numpy as np


def exact_projector_probability(psi: np.ndarray, e: np.ndarray) -> float:
    return float(psi.T @ e @ psi)

