"""The spatial Jacobian of the piecewise affine warp."""

import numpy as np
from numpy.testing import assert_allclose

import menpo.io as mio
from menpo.shape import PointCloud


def training_shapes(n=1):
    face = mio.import_builtin_asset.breakingbad_pts()["PTS"]
    return [PointCloud(face.points - face.centre())]


def warped_pwa():
    from menpofit.transform import DifferentiablePiecewiseAffine

    source = training_shapes(1)[0]
    rng = np.random.RandomState(2)
    target = PointCloud(
        source.points @ np.array([[1.1, 0.4], [-0.3, 0.9]]).T
        + rng.randn(*source.points.shape)
    )
    return DifferentiablePiecewiseAffine(source, target)


def test_pwa_d_dx_inside_triangles_is_the_derivative_of_the_warp():
    pwa = warped_pwa()
    # the centroids of the triangles, well away from their edges
    points = pwa.source.points[pwa.trilist].mean(axis=1)
    h = 1e-5
    numeric = np.stack(
        [
            (pwa.apply(points + h * e) - pwa.apply(points - h * e)) / (2 * h)
            for e in np.eye(2)
        ],
        axis=2,
    )
    # (finite differences of the barycentric coordinates are good to about 1e-6 here)
    assert_allclose(pwa.d_dx(points), numeric, atol=1e-5)


def test_pwa_d_dx_at_a_vertex_is_the_mean_over_its_triangles():
    pwa = warped_pwa()
    centroids = pwa.source.points[pwa.trilist].mean(axis=1)
    per_triangle = pwa.d_dx(centroids)
    d_dx = pwa.d_dx(pwa.source.points)
    for v in np.unique(pwa.trilist):
        triangles = np.any(pwa.trilist == v, axis=1)
        assert_allclose(d_dx[v], per_triangle[triangles].mean(axis=0), atol=1e-12)
