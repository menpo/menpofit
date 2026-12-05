"""The composition of model-driven warps against exact composition."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import AlignmentAffine, Rotation, Translation, UniformScale

from menpofit.modelinstance import OrthoPDM
from menpofit.test.pdm_jacobian_test import posed, training_shapes


@pytest.fixture(scope="module")
def pdm():
    return OrthoPDM(training_shapes())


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
