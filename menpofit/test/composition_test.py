"""The Jacobians of the shape models and warps, and the composition of model-driven warps, against finite
differences and exact composition."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import menpo.io as mio
from menpo.shape import PointCloud
from menpo.transform import Rotation, Translation, UniformScale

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
