from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from menpo.image import Image
from menpo.shape import TriMesh
from menpo.transform import Rotation, Translation
from numpy.testing import assert_allclose

from menpo.feature import gradient
from menpo.model import PCAModel, PCAVectorModel
from menpo3d.camera import PerspectiveCamera, PerspectiveProjection

from menpofit.morphable_model.algorithm.sampling import (
    SurfaceSamples,
    shape_basis_at,
    texture_at,
    visible_samples,
)
from menpofit.morphable_model.algorithm.system import NormalEquations
from menpofit.morphable_model.algorithm.terms import (
    ProjectOut,
    data_term,
    landmark_term,
)
from menpofit.morphable_model.derivatives import (
    n_camera_parameters,
    update_camera,
)

IMAGE_SHAPE = (120, 160)
N_CHANNELS = 3


def orthonormal_rows(rng: Any, n: int, d: int) -> Any:
    q, _ = np.linalg.qr(rng.randn(d, n))
    return q.T


def make_models(n_shape: int = 5, n_texture: int = 4) -> tuple[Any, Any, TriMesh]:
    # a bumpy grid about 0.2 units across, with random orthonormal shape and texture models
    rng = np.random.RandomState(0)
    grid = TriMesh.init_2d_grid((10, 10))
    xy = (grid.points - 4.5) * 0.02
    z = 0.02 * np.sin(xy[:, 0] * 20) * np.cos(xy[:, 1] * 15)
    mean = TriMesh(np.column_stack([xy, z]), trilist=grid.trilist)
    n_vertices = mean.n_points
    shape = PCAModel.init_from_components(
        orthonormal_rows(rng, n_shape, 3 * n_vertices),
        np.linspace(4e-4, 1e-4, n_shape),
        mean,
        50,
        True,
    )
    texture = PCAVectorModel.init_from_components(
        orthonormal_rows(rng, n_texture, N_CHANNELS * n_vertices),
        np.linspace(0.5, 0.1, n_texture),
        0.5 + 0.1 * rng.rand(N_CHANNELS * n_vertices),
        50,
        True,
    )
    return shape, texture, mean


def make_camera() -> PerspectiveCamera:
    rotation = Rotation.init_from_3d_ccw_angle_around_x(170).compose_before(
        Rotation.init_from_3d_ccw_angle_around_y(10)
    )
    R = Rotation(rotation.h_matrix[:3, :3])
    return PerspectiveCamera(
        R,
        Translation(np.array([0.01, -0.02, 1.0])),
        PerspectiveProjection(400.0, IMAGE_SHAPE),
    )


def test_the_normal_equations_step_is_the_least_squares_solution() -> None:
    rng = np.random.RandomState(0)
    system = NormalEquations({"a": 3, "b": 2, "c": 4})
    r1, A1a, A1c = rng.randn(10), rng.randn(10, 3), rng.randn(10, 4)
    r2, A2b = rng.randn(6), rng.randn(6, 2)
    v = rng.randn(4)
    system.add(0.7, r1, {"a": A1a, "c": A1c})
    system.add(2.0, r2, {"b": A2b})
    system.add_prior(0.3, "c", v)
    step = system.solve()
    # the same problem, stacked: minimise sum w ||r + A d||^2
    A = np.zeros((10 + 6 + 4, 9))
    A[:10, 0:3], A[:10, 5:9] = np.sqrt(0.7) * A1a, np.sqrt(0.7) * A1c
    A[10:16, 3:5] = np.sqrt(2.0) * A2b
    A[16:, 5:9] = np.sqrt(0.3) * np.eye(4)
    b = -np.concatenate([np.sqrt(0.7) * r1, np.sqrt(2.0) * r2, np.sqrt(0.3) * v])
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    assert_allclose(
        np.concatenate([step["a"], step["b"], step["c"]]), expected, atol=1e-12
    )
    assert system.cost == pytest.approx(0.7 * r1 @ r1 + 2.0 * r2 @ r2 + 0.3 * v @ v)


def test_the_normal_equations_check_their_blocks() -> None:
    system = NormalEquations({"a": 3})
    with pytest.raises(ValueError):
        system.add(1.0, np.zeros(2), {"b": np.zeros((2, 3))})
    with pytest.raises(ValueError):
        system.add(1.0, np.zeros(2), {"a": np.zeros((2, 2))})
    with pytest.raises(ValueError):
        system.add_prior(1.0, "a", np.zeros(2))


def test_samples_interpolate_per_vertex_values() -> None:
    samples = SurfaceSamples(
        np.array([[0, 1, 2], [2, 3, 4]]), np.array([[0.2, 0.3, 0.5], [1, 0, 0]])
    )
    values = np.arange(10.0).reshape(5, 2)
    assert_allclose(
        samples.interpolate(values),
        [0.2 * values[0] + 0.3 * values[1] + 0.5 * values[2], values[2]],
    )
    at = SurfaceSamples.at_vertices(np.array([4, 1]))
    assert_allclose(at.interpolate(values), values[[4, 1]])


def test_the_shape_basis_at_samples_is_the_change_of_the_instance() -> None:
    shape, _, mean = make_models()
    rng = np.random.RandomState(1)
    samples = SurfaceSamples(
        mean.trilist[rng.randint(0, mean.n_tris, 30)], rng.dirichlet(np.ones(3), 30)
    )
    basis = shape_basis_at(shape, samples)
    w = rng.randn(shape.n_components)
    at = samples.interpolate(shape.instance(w, normalized_weights=True).points)
    for k in range(shape.n_components):
        e = np.zeros_like(w)
        e[k] = 1
        moved = samples.interpolate(
            shape.instance(w + e, normalized_weights=True).points
        )
        assert_allclose(basis[:, :, k], moved - at, atol=1e-12)


def test_the_texture_at_samples_is_ordered_channel_by_channel() -> None:
    # a texture vector is vertex by vertex; an image sampled at points is channel by channel
    _, texture, mean = make_models()
    rng = np.random.RandomState(2)
    samples = SurfaceSamples(
        mean.trilist[rng.randint(0, mean.n_tris, 30)], rng.dirichlet(np.ones(3), 30)
    )
    t_mean, t_basis = texture_at(texture, samples, N_CHANNELS)
    c = rng.randn(texture.n_components)
    instance = texture.instance(c, normalized_weights=True).reshape(-1, N_CHANNELS)
    expected = samples.interpolate(instance).T  # (n_channels, n_samples)
    assert t_mean.shape == (N_CHANNELS, 30)
    assert_allclose(t_mean.ravel() + t_basis @ c, expected.ravel(), atol=1e-12)


def test_visible_samples() -> None:
    shape, _, mean = make_models()
    camera = make_camera()
    in_image = camera.apply(mean)
    every = visible_samples(in_image, IMAGE_SHAPE, None, np.random.default_rng(0))
    assert every.n_samples > 500
    assert np.all(every.bcoords >= -1e-9)
    assert_allclose(every.bcoords.sum(axis=1), 1)
    some = visible_samples(in_image, IMAGE_SHAPE, 100, np.random.default_rng(0))
    again = visible_samples(in_image, IMAGE_SHAPE, 100, np.random.default_rng(0))
    assert some.n_samples == 100
    assert_allclose(some.bcoords, again.bcoords)
    # the samples project to pixel centres
    projected = some.interpolate(in_image.points)[:, :2]
    assert_allclose(projected, np.round(projected), atol=1e-6)


def linear_image() -> tuple[Image, Any]:
    # each channel is linear in (row, column): its gradient is exact, and so is its bilinear interpolation
    slopes = np.array(
        [[0.01, -0.02], [0.03, 0.005], [-0.015, 0.01]]
    )  # (channel, (row, column))
    rows, cols = np.mgrid[: IMAGE_SHAPE[0], : IMAGE_SHAPE[1]].astype(float)
    pixels = np.stack([0.5 + s[0] * (rows - 60) + s[1] * (cols - 80) for s in slopes])
    return Image(pixels), slopes


def sampled_problem() -> tuple[Any, ...]:
    shape, texture, mean = make_models()
    camera = make_camera()
    w = np.random.RandomState(3).randn(shape.n_components) * 0.5
    instance = shape.instance(w, normalized_weights=True)
    samples = visible_samples(
        camera.apply(instance), IMAGE_SHAPE, 80, np.random.default_rng(1)
    )
    return shape, texture, camera, w, samples


def projections(camera: Any, shape: Any, w: Any, samples: Any) -> Any:
    points = samples.interpolate(shape.instance(w, normalized_weights=True).points)
    return camera.apply(points)[:, :2]


def test_the_data_term_is_the_texture_less_the_image_with_its_linearisation() -> None:
    shape, texture, camera, w, samples = sampled_problem()
    image, slopes = linear_image()
    instance = shape.instance(w, normalized_weights=True)
    points_in_view = samples.interpolate(camera.view_transform.apply(instance.points))
    t_mean, _ = texture_at(texture, samples, N_CHANNELS)
    for with_f in (False, True):
        r, J = data_term(
            camera,
            points_in_view,
            shape_basis_at(shape, samples),
            t_mean,
            image,
            gradient(image),
            with_f,
        )
        projected = projections(camera, shape, w, samples)
        image_values = (
            0.5 + (projected - [60, 80]) @ slopes.T
        )  # (n_samples, n_channels)
        # cv2 samples at 1/32 of a pixel
        assert_allclose(
            r, (t_mean - image_values.T).ravel(), atol=np.abs(slopes).max() / 32
        )
        # -dI/dtheta = -(the image's slopes) . (the finite difference of the projections)
        h = 1e-6
        for k in range(shape.n_components):
            e = np.zeros_like(w)
            e[k] = h
            d = (
                projections(camera, shape, w + e, samples)
                - projections(camera, shape, w - e, samples)
            ) / (2 * h)
            assert_allclose(
                J["shape"][:, k], -(d @ slopes.T).T.ravel(), rtol=1e-5, atol=1e-8
            )
        n = n_camera_parameters(camera, with_f)
        assert J["camera"].shape == (N_CHANNELS * samples.n_samples, n)
        for k in range(n):
            e = np.zeros(n)
            e[k] = h
            d = (
                projections(update_camera(camera, e, with_f), shape, w, samples)
                - projections(update_camera(camera, -e, with_f), shape, w, samples)
            ) / (2 * h)
            assert_allclose(
                J["camera"][:, k], -(d @ slopes.T).T.ravel(), rtol=1e-5, atol=1e-8
            )


def landmark_problem() -> tuple[Any, ...]:
    shape, _, mean = make_models()
    vertices = np.arange(0, mean.n_points, 7)
    return shape, SurfaceSamples.at_vertices(vertices), make_camera()


def test_the_landmark_jacobian_matches_finite_differences() -> None:
    shape, at, camera = landmark_problem()
    w = np.random.RandomState(4).randn(shape.n_components) * 0.5
    target = projections(camera, shape, w, at) + 0.5
    points_in_view = at.interpolate(
        camera.view_transform.apply(shape.instance(w, normalized_weights=True).points)
    )
    r, J = landmark_term(
        camera, points_in_view, shape_basis_at(shape, at), target, True
    )
    assert_allclose(r, -0.5 * np.ones(2 * at.n_samples), atol=1e-9)
    h = 1e-6
    for k in range(shape.n_components):
        e = np.zeros_like(w)
        e[k] = h
        d = (
            projections(camera, shape, w + e, at)
            - projections(camera, shape, w - e, at)
        ) / (2 * h)
        assert_allclose(J["shape"][:, k], d.ravel(), rtol=1e-5, atol=1e-8)


def test_gauss_newton_on_the_landmarks_recovers_the_shape_and_the_camera() -> None:
    # the signs of the terms, the system and the camera update agree: Gauss-Newton converges to the answer
    shape, at, true_camera = landmark_problem()
    true_w = np.random.RandomState(5).randn(shape.n_components)
    target = projections(true_camera, shape, true_w, at)
    camera = update_camera(
        true_camera, np.array([0.03, -0.02, 0.04, 0.01, -0.01, 0.05])
    )
    w = np.zeros(shape.n_components)
    basis = shape_basis_at(shape, at)
    for _ in range(15):
        system = NormalEquations(
            {"shape": shape.n_components, "camera": n_camera_parameters(camera)}
        )
        points_in_view = at.interpolate(
            camera.view_transform.apply(
                shape.instance(w, normalized_weights=True).points
            )
        )
        system.add(1.0, *landmark_term(camera, points_in_view, basis, target))
        system.add_prior(1e-12, "shape", w)
        step = system.solve()
        w = w + step["shape"]
        camera = update_camera(camera, step["camera"])
    assert_allclose(projections(camera, shape, w, at), target, atol=1e-6)
    assert_allclose(w, true_w, atol=1e-4)


def test_project_out_removes_the_span_of_a_basis_that_is_not_orthonormal() -> None:
    rng = np.random.RandomState(6)
    basis = rng.randn(40, 5) * [1, 2, 3, 4, 5]
    P = ProjectOut(basis)
    assert_allclose(P(basis), 0, atol=1e-12)
    x = rng.randn(40, 3)
    assert_allclose(P(P(x)), P(x), atol=1e-12)
    # what is left is orthogonal to the basis, and the rest is in its span
    assert_allclose(basis.T @ P(x), 0, atol=1e-12)
    coefficients = np.linalg.lstsq(basis, x - P(x), rcond=None)[0]
    assert_allclose(basis @ coefficients, x - P(x), atol=1e-12)
    with pytest.raises(ValueError):
        ProjectOut(rng.randn(3, 5))


def test_project_out_of_a_basis_that_is_not_of_full_rank() -> None:
    # a repeated column: the Gram matrix is singular, and the projection is still onto the complement of the span
    rng = np.random.RandomState(7)
    basis = rng.randn(30, 3)
    basis = np.column_stack([basis, basis[:, 0]])
    P = ProjectOut(basis)
    x = rng.randn(30, 2)
    assert_allclose(basis.T @ P(x), 0, atol=1e-10)
    assert_allclose(P(P(x)), P(x), atol=1e-10)


def test_project_out_of_a_float32_basis_is_accurate_even_when_ill_conditioned() -> None:
    # columns of very different scales are harmless; near-collinear columns are not: their float32 Gram matrix
    # loses the projection's accuracy (1e-2 at collinearity 1e-3) or cannot be factored (1e-4)
    rng = np.random.RandomState(8)
    x = rng.randn(400, 3)
    for collinearity in (None, 1e-3, 1e-4):
        basis = rng.randn(400, 20) * np.logspace(0, -3, 20)
        if collinearity is not None:
            basis[:, -1] = basis[:, 0] + collinearity * rng.randn(400)
        basis = basis.astype(np.float32)
        P = ProjectOut(basis)
        q, _ = np.linalg.qr(basis.astype(np.float64))
        exact = x - q @ (q.T @ x)
        assert np.abs(P(x) - exact).max() < 1e-4 * np.abs(exact).max(), collinearity
