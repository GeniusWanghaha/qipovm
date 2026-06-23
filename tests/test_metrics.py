import numpy as np

from src.metrics.open_set import fpr_at_95_tpr, ood_auroc
from src.metrics.statistics import bootstrap_ci


def test_auroc_correct_direction():
    assert ood_auroc(np.array([0.9, 0.8]), np.array([0.2, 0.1])) == 1.0


def test_fpr95_basic():
    val = fpr_at_95_tpr(np.array([1.0] * 20), np.array([0.0, 1.1]))
    assert val == 0.5


def test_bootstrap_ci_shape():
    lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0]), n_boot=20)
    assert lo <= hi

