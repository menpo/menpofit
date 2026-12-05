import numpy as np
from menpo.shape import PointCloud
from scipy.linalg import cho_solve

from menpofit.clm.algorithm.gd import RegularisedLandmarkMeanShift
from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble
from menpofit.modelinstance import OrthoPDM


def _rlms():
    rng = np.random.RandomState(0)
    base = rng.randn(10, 2) * 20
    shapes = [PointCloud(base + rng.randn(10, 2)) for _ in range(30)]
    # the algorithm only reads the search shape of the experts
    experts = object.__new__(CorrelationFilterExpertEnsemble)
    experts.patch_shape = (5, 5)
    return RegularisedLandmarkMeanShift(experts, OrthoPDM(shapes))


def test_map_hessian_is_diagonal_for_an_orthonormal_shape_basis():
    algorithm = _rlms()
    # the OrthoPDM jacobian is orthonormal, so J^T J + diag(rho2 / lambda) is diagonal
    assert np.allclose(algorithm.JJ, np.eye(algorithm.JJ.shape[0]), atol=1e-12)
    v = np.random.RandomState(1).randn(algorithm.JJ.shape[0])
    expected = v / (1 + algorithm.rho2_inv_L)
    assert np.allclose(cho_solve(algorithm.JJ_prior_factor, v), expected, atol=1e-12)
