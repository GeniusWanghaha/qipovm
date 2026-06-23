import numpy as np

from src.models.qipovm import QIPOVMProto


def toy_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(15, 8))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = np.repeat(np.arange(5), 3)
    return x, y


def test_povm_completeness_and_psd():
    x, y = toy_data()
    model = QIPOVMProto(lambda_prior=0.1, rank="full").fit(x, y, 5)
    assert model.completeness_error() < 1e-5
    assert model.min_eigenvalue() > -1e-7


def test_probabilities_nonnegative_and_known_sum_le_one():
    x, y = toy_data()
    model = QIPOVMProto(lambda_prior=0.3, rank=2).fit(x, y, 5)
    s = model.scores(x)
    assert np.all(s >= -1e-8)
    assert np.all(s.sum(axis=1) <= 1 + 1e-6)


def test_lambda_increases_unknown_prior_mass():
    x, y = toy_data()
    low = QIPOVMProto(lambda_prior=0.01).fit(x, y, 5)
    high = QIPOVMProto(lambda_prior=3.0).fit(x, y, 5)
    e0_low = np.mean(np.einsum("ij,jk,ik->i", x, low.e0, x))
    e0_high = np.mean(np.einsum("ij,jk,ik->i", x, high.e0, x))
    assert e0_high > e0_low


def test_qipovm_alternative_scores_and_hybrid_beta_endpoints():
    from src.models.adaptive_subspace import AdaptiveSubspace
    from src.models.qipovm import HybridProjectorQIPOVM

    x, y = toy_data()
    for score in ["g_max", "g_sum", "g_margin", "g_ratio"]:
        model = QIPOVMProto(lambda_prior=0.1, score=score).fit(x, y, 5)
        assert model.known_score(x).shape == (len(x),)
    hybrid0 = HybridProjectorQIPOVM(lambda_prior=0.1, hybrid_beta=0.0).fit(x, y, 5)
    proj = AdaptiveSubspace().fit(x, y, 5)
    np.testing.assert_allclose(hybrid0.scores(x), proj.scores(x), atol=1e-7)

