"""The thin plate splines' spatial Jacobian against finite differences of the warp."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.shape import PointCloud

from menpofit.transform import DifferentiableThinPlateSplines
from menpofit.transform.rbf import DifferentiableR2LogR2RBF, DifferentiableR2LogRRBF


@pytest.mark.parametrize("kernel", [DifferentiableR2LogR2RBF, DifferentiableR2LogRRBF])
def test_d_dx_is_the_derivative_of_the_warp(kernel):
    # d_dx[i, j, k] is d (warped point i)_j / d (point i)_k, at the control points and between them (it only ran
    # when there were as many points as control points, and then took the kernel's axes the wrong way round)
    rng = np.random.RandomState(0)
    source = PointCloud(rng.rand(12, 2) * 100)
    target = PointCloud(source.points + rng.randn(12, 2) * 5)
    tps = DifferentiableThinPlateSplines(source, target, kernel=kernel(source.points))
    eps = 1e-4
    for points in (source.points, rng.rand(7, 2) * 100):
        finite = np.stack(
            [
                (tps.apply(points + e) - tps.apply(points - e)) / (2 * eps)
                for e in np.eye(2) * eps
            ],
            axis=-1,
        )
        assert_allclose(tps.d_dx(points), finite, atol=1e-6)


def test_d_dx_of_an_affine_tps_is_its_matrix():
    # a thin plate spline between affinely related points is that affine map
    rng = np.random.RandomState(1)
    source = PointCloud(rng.rand(10, 2) * 50)
    matrix = np.array([[1.2, -0.3], [0.4, 0.9]])
    tps = DifferentiableThinPlateSplines(
        source, PointCloud(source.points @ matrix.T + 3)
    )
    assert_allclose(
        tps.d_dx(rng.rand(5, 2) * 50), np.broadcast_to(matrix, (5, 2, 2)), atol=1e-8
    )
