"""The Jacobians of the shape models and warps, and the composition of model-driven warps, against finite
differences and exact composition."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import menpo.io as mio
from menpo.shape import PointCloud
from menpo.transform import AlignmentAffine, Rotation, Translation, UniformScale

from menpofit.modelinstance import OrthoPDM


def training_shapes(n=30):
    # a face shape deformed at random: enough variation for a shape model with several components
    face = mio.import_builtin_asset.breakingbad_pts()["PTS"]
    face = PointCloud(face.points - face.centre())
    rng = np.random.RandomState(0)
    modes = rng.randn(4, *face.points.shape) * 4
    return [
        PointCloud(face.points + np.tensordot(rng.randn(4), modes, 1)) for _ in range(n)
    ]


@pytest.fixture(scope="module")
def pdm():
    return OrthoPDM(training_shapes())


def finite_difference_d_dp(pdm, p, h=1e-6):
    columns = []
    for k in range(len(p)):
        step = np.zeros_like(p)
        step[k] = h
        pdm._from_vector_inplace(p + step)
        plus = pdm.target.points.copy()
        pdm._from_vector_inplace(p - step)
        columns.append((plus - pdm.target.points) / (2 * h))
    pdm._from_vector_inplace(p)
    return np.stack(columns, axis=1)


def posed(pdm):
    # the mean rotated by 30 degrees and scaled by 1.3 about its centre, then deformed
    mean = pdm.model.mean()
    c = mean.centre()
    pose = (
        Translation(-c)
        .compose_before(UniformScale(1.3, 2))
        .compose_before(Rotation.init_from_2d_ccw_angle(30))
        .compose_before(Translation(c + 7))
    )
    pdm.set_target(pose.apply(mean))
    p = pdm.as_vector().copy()
    p[4:] += np.random.RandomState(1).randn(len(p) - 4) * 2
    return p


def test_ortho_pdm_d_dp_is_the_derivative_of_its_target_at_rest(pdm):
    pdm.set_target(pdm.model.mean())
    p = pdm.as_vector().copy()
    assert_allclose(pdm.d_dp(None), finite_difference_d_dp(pdm, p), atol=1e-6)


def test_ortho_pdm_d_dp_is_the_derivative_of_its_target_away_from_rest(pdm):
    p = posed(pdm)
    pdm._from_vector_inplace(p)
    numeric = finite_difference_d_dp(pdm, p)
    assert_allclose(pdm.d_dp(None), numeric, atol=1e-6 * np.abs(numeric).max())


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


def model_driven_warp(pdm, pose=True):
    from menpofit.transform import DifferentiablePiecewiseAffine, OrthoMDTransform

    # a source frame that is a similarity of the model's mean (as an AAM's reference frame is), so the warp
    # at rest is not the identity
    mean = pdm.model.mean()
    source = PointCloud((mean.points - mean.centre()) * 1.2 + 50)
    pdm.set_target(mean)
    md = OrthoMDTransform(pdm.copy(), DifferentiablePiecewiseAffine, source=source)
    if pose:
        md._from_vector_inplace(posed(md.pdm))
    return md


def test_composing_with_no_increment_changes_nothing(pdm):
    md = model_driven_warp(pdm)
    before = md.target.points.copy()
    md.compose_after_from_vector_inplace(np.zeros(md.n_parameters))
    assert_allclose(md.target.points, before, atol=1e-10)


def test_composing_with_a_similarity_pose_is_exact_to_first_order(pdm):
    # when the current warp is a similarity (every triangle the same affine map), composing with an increment
    # is the warp of the source's vertices moved by the increment, exactly; what is left is the shape model's
    # projection, second order in the increment
    md = model_driven_warp(pdm, pose=False)
    mean = md.pdm.model.mean()
    c = mean.centre()
    pose = (
        Translation(-c)
        .compose_before(UniformScale(1.3, 2))
        .compose_before(Rotation.init_from_2d_ccw_angle(30))
        .compose_before(Translation(c + 7))
    )
    md.set_target(pose.apply(mean))
    start = md.as_vector().copy()
    source = md.transform.source.points
    direction = np.random.RandomState(3).randn(md.n_parameters)
    displacement = np.einsum("ipk, p -> ik", md._rest_d_dp(), direction)
    errors = []
    for eps in (1e-2, 1e-3):
        md._from_vector_inplace(start)
        # the warp is one affine map: apply it beyond the source's hull too
        affine = AlignmentAffine(md.transform.source, md.target)
        expected = affine.apply(source + eps * displacement)
        md.compose_after_from_vector_inplace(eps * direction)
        errors.append(np.abs(md.target.points - expected).max() / eps)
    assert errors[0] < 1e-2 and errors[1] < errors[0] / 5


def test_jp_is_the_first_order_change_of_the_composition(pdm):
    md = model_driven_warp(pdm)
    start = md.as_vector().copy()
    direction = np.random.RandomState(4).randn(md.n_parameters)
    Jp = md.Jp()
    eps = 1e-5
    md.compose_after_from_vector_inplace(eps * direction)
    assert_allclose(
        (md.as_vector() - start) / eps, Jp @ direction, rtol=1e-3, atol=1e-4
    )
