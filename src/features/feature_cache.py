from pathlib import Path

import numpy as np


def save_features(path: str, x: np.ndarray, y: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, y=y)


def load_features(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["x"], data["y"]

