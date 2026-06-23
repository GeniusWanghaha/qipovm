import numpy as np

from src.data.datasets import load_smoke_digits
from src.data.episodic_sampler import sample_open_set_episode


def test_support_query_ood_nonoverlap_and_counts():
    _, y = load_smoke_digits()
    ep = sample_open_set_episode(y, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], 5, 3, 20, 100, 7, 0)
    assert len(set(ep.support_idx) & set(ep.query_idx)) == 0
    assert len(set(ep.support_idx) & set(ep.unknown_idx)) == 0
    assert all(np.sum(ep.support_y == c) == 3 for c in range(5))
    assert set(ep.unknown_classes).isdisjoint(ep.known_classes)


def test_seed_reproducible():
    _, y = load_smoke_digits()
    a = sample_open_set_episode(y, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], 5, 1, 20, 100, 11, 4)
    b = sample_open_set_episode(y, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], 5, 1, 20, 100, 11, 4)
    np.testing.assert_array_equal(a.support_idx, b.support_idx)
    np.testing.assert_array_equal(a.query_idx, b.query_idx)
    np.testing.assert_array_equal(a.unknown_idx, b.unknown_idx)

