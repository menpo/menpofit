"""The derivative of a thin plate spline warp with respect to its landmarks."""

import numpy as np
from numpy.testing import assert_allclose

from menpo.shape import PointCloud

from menpofit.transform import DifferentiableThinPlateSplines


def source(coincident=False):
    points = np.random.RandomState(0).uniform(0, 100, size=(12, 2))
    if coincident:
        points[5] = points[4]
    return PointCloud(points)


def finite_difference_d_dl(src, points, h=1e-5):
    # the change of the warped points per unit change of each target landmark, at target = source
    out = np.zeros((len(points), src.n_points, 2))
    for c in range(src.n_points):
        for d in range(2):
            step = np.zeros_like(src.points)
            step[c, d] = h
            plus = DifferentiableThinPlateSplines(
                src, PointCloud(src.points + step)
            ).apply(points)
            minus = DifferentiableThinPlateSplines(
                src, PointCloud(src.points - step)
            ).apply(points)
            out[:, c, d] = (plus - minus)[:, d] / (2 * h)
    return out


def test_d_dl_is_the_derivative_with_respect_to_the_landmarks():
    src = source()
    points = np.random.RandomState(1).uniform(10, 90, size=(20, 2))
    tps = DifferentiableThinPlateSplines(src, src)
    assert_allclose(tps.d_dl(points), finite_difference_d_dl(src, points), atol=1e-6)


def test_d_dl_with_coincident_landmarks():
    # the system is singular: moving all the landmarks together still moves every point with them
    src = source(coincident=True)
    points = np.random.RandomState(1).uniform(10, 90, size=(20, 2))
    d_dl = DifferentiableThinPlateSplines(src, src).d_dl(points)
    assert np.all(np.isfinite(d_dl))
    assert_allclose(d_dl.sum(axis=1), 1, atol=1e-8)
