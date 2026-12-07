from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from menpo.transform import Rotation, Translation
from numpy.testing import assert_allclose

pytest.importorskip("menpo3d")

from menpo3d.camera import (  # noqa: E402
    OrthographicCamera,
    OrthographicProjection,
    PerspectiveCamera,
    PerspectiveProjection,
)

from menpofit.morphable_model.derivatives import (  # noqa: E402
    d_projection_d_camera_parameters,
    d_projection_d_shape_parameters,
    n_camera_parameters,
    update_camera,
)

IMAGE_SHAPE = (480, 640)
CAMERAS = {
    # a face-sized object about 1.5 units from a perspective camera, and an orthographic one
    "perspective": (PerspectiveCamera, PerspectiveProjection, 600.0, 1.5),
    "orthographic": (OrthographicCamera, OrthographicProjection, 300.0, 0.0),
}


def make_camera(kind: str) -> Any:
    camera_cls, projection_cls, f, depth = CAMERAS[kind]
    rng = np.random.RandomState(0)
    q = rng.randn(4)
    rotation = Rotation.init_3d_from_quaternion(q / np.linalg.norm(q))
    translation = Translation(np.array([0.05, -0.03, depth]))
    return camera_cls(rotation, translation, projection_cls(f, IMAGE_SHAPE))


def model(n_points: int = 25, n_params: int = 6) -> tuple[Any, Any, Any]:
    rng = np.random.RandomState(1)
    mean = rng.randn(n_points, 3) * 0.1
    basis = rng.randn(n_points, 3, n_params) * 0.01
    weights = rng.randn(n_params)
    return mean, basis, weights


def projected(camera: Any, points: Any) -> Any:
    return camera.apply(points)[:, :2]  # (row, column)


@pytest.mark.parametrize("kind", CAMERAS)
def test_shape_derivative_matches_finite_differences(kind: str) -> None:
    camera = make_camera(kind)
    mean, basis, a = model()
    points = mean + basis @ a
    J = d_projection_d_shape_parameters(
        camera, camera.view_transform.apply(points), basis
    )
    assert J.shape == (len(points), basis.shape[2], 2)
    h = 1e-6
    for k in range(basis.shape[2]):
        e = np.zeros_like(a)
        e[k] = h
        fd = (
            projected(camera, mean + basis @ (a + e))
            - projected(camera, mean + basis @ (a - e))
        ) / (2 * h)
        assert_allclose(J[:, k], fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())


@pytest.mark.parametrize("with_focal_length", [False, True])
@pytest.mark.parametrize("kind", CAMERAS)
def test_camera_derivative_matches_finite_differences_of_the_update(
    kind: str, with_focal_length: bool
) -> None:
    # the derivative is of the update update_camera applies, at a generic rotation and translation
    camera = make_camera(kind)
    mean, basis, a = model()
    points = mean + basis @ a
    J = d_projection_d_camera_parameters(
        camera, camera.view_transform.apply(points), with_focal_length
    )
    n = n_camera_parameters(camera, with_focal_length)
    assert J.shape == (len(points), n, 2)
    h = 1e-6
    for k in range(n):
        e = np.zeros(n)
        e[k] = h
        fd = (
            projected(update_camera(camera, e, with_focal_length), points)
            - projected(update_camera(camera, -e, with_focal_length), points)
        ) / (2 * h)
        assert_allclose(J[:, k], fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())


def test_an_orthographic_update_has_no_depth_translation() -> None:
    # the projection does not depend on it: a column of zeros would make the system singular
    assert n_camera_parameters(make_camera("perspective")) == 6
    assert n_camera_parameters(make_camera("orthographic")) == 5
    assert n_camera_parameters(make_camera("orthographic"), True) == 6


def test_update_camera_leaves_the_camera_unchanged_and_keeps_its_type() -> None:
    for kind in CAMERAS:
        camera = make_camera(kind)
        before = camera.as_vector().copy()
        n = n_camera_parameters(camera, True)
        updated = update_camera(camera, np.full(n, 0.01), with_focal_length=True)
        assert type(updated) is type(camera)
        assert_allclose(camera.as_vector(), before)
        assert not np.allclose(updated.as_vector(), before)
        # the rotation stays a rotation
        R = updated.rotation_transform.h_matrix[:3, :3]
        assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_a_zero_update_changes_nothing() -> None:
    camera = make_camera("perspective")
    updated = update_camera(camera, np.zeros(n_camera_parameters(camera)))
    assert_allclose(updated.as_vector(), camera.as_vector(), atol=1e-12)


def test_an_update_of_the_wrong_size_fails() -> None:
    camera = make_camera("orthographic")
    with pytest.raises(ValueError):
        update_camera(camera, np.zeros(6))
