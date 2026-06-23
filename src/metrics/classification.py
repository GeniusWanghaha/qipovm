from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def id_accuracy(scores: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean(np.argmax(scores, axis=1) == y_true))


def macro_f1(scores: np.ndarray, y_true: np.ndarray) -> float:
    return float(f1_score(y_true, np.argmax(scores, axis=1), average="macro"))

