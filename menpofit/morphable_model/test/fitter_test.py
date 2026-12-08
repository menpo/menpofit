from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpofit.morphable_model import (
    MorphableModelFitter,
    MorphableModelResult,
    ProjectOutForwardAdditive,
    SimultaneousForwardAdditive,
)
from menpofit.morphable_model.algorithm import system
from menpofit.morphable_model.test.lk_test import (
    make_camera,
    make_model,
    render,
)

TRUE_W = np.array([0.8, -0.6, 0.5, -0.4])


@pytest.fixture(scope="module")
def problem() -> dict[str, Any]:
    model = make_model()
    camera = make_camera()
    image, landmarks = render(model, TRUE_W, np.array([0.6, -0.5, 0.4]), camera)
    return dict(model=model, camera=camera, image=image, landmarks=landmarks)


def fitter(problem: dict[str, Any], **kwargs: Any) -> MorphableModelFitter:
    return MorphableModelFitter(
        problem["model"],
        n_samples=None,
        data_weight=100.0,
        shape_prior_weight=1e-6,
        eps=0,
        **kwargs,
    )


def test_a_fit_from_the_landmarks_with_the_focal_length_known(
    problem: dict[str, Any],
) -> None:
    f = problem["camera"].projection_transform.focal_length
    result = fitter(problem).fit_from_shape(
        problem["image"], problem["landmarks"], focal_length=f, max_iters=10
    )
    assert isinstance(result, MorphableModelResult)
    assert not result.diverged
    assert result.final_camera.projection_transform.focal_length == f
    assert_allclose(result.shape_parameters[-1], TRUE_W, atol=0.01)
    assert (
        np.linalg.norm(
            result.final_shape.points - problem["landmarks"].points, axis=1
        ).max()
        < 0.05
    )


def test_a_fit_from_the_landmarks_optimises_an_unknown_focal_length(
    problem: dict[str, Any],
) -> None:
    # it starts from the image's larger side, 100 pixels, against 350
    result = fitter(problem).fit_from_shape(
        problem["image"], problem["landmarks"], max_iters=30
    )
    assert result.initial_camera.projection_transform.focal_length == 100
    f = result.final_camera.projection_transform.focal_length
    assert f == pytest.approx(
        problem["camera"].projection_transform.focal_length, rel=0.1
    )
    assert (
        np.linalg.norm(
            result.final_shape.points - problem["landmarks"].points, axis=1
        ).mean()
        < 0.05
    )


def test_the_result_is_a_menpofit_result(problem: dict[str, Any]) -> None:
    result = fitter(problem).fit_from_shape(
        problem["image"],
        problem["landmarks"],
        focal_length=350.0,
        max_iters=4,
        gt_shape=problem["landmarks"],
    )
    assert result.n_iters == 4
    # the given landmarks, then the projected model landmarks at the start and after each iteration
    assert len(result.shapes) == 1 + 5
    assert result.shapes[0] is result.initial_shape
    assert (
        len(result.shape_parameters)
        == len(result.cameras)
        == len(result.costs)
        == len(result.meshes)
        == 5
    )
    assert result.final_error() < result.reconstructed_initial_error()
    assert result.final_mesh.n_points == problem["model"].shape_model.mean().n_points
    in_image = result.mesh_in_image()
    assert_allclose(
        in_image.points[problem["model"].model_landmarks_index][:, :2],
        result.final_shape.points,
        atol=1e-9,
    )


def test_a_step_behind_the_camera_stops_the_fit(
    problem: dict[str, Any], monkeypatch: Any
) -> None:
    solve = system.NormalEquations.solve

    def behind(self: Any) -> dict[str, Any]:
        step = solve(self)
        step["camera"][-1] = -100.0  # the depth translation: far behind the camera
        return step

    monkeypatch.setattr(system.NormalEquations, "solve", behind)
    result = fitter(problem).fit_from_shape(
        problem["image"], problem["landmarks"], focal_length=350.0, max_iters=5
    )
    assert result.diverged
    # it ends where it started, before the step
    assert result.n_iters == 0
    assert len(result.shape_parameters) == len(result.cameras) == len(result.costs) == 1


@pytest.mark.parametrize(
    "algorithm", [ProjectOutForwardAdditive, SimultaneousForwardAdditive]
)
def test_the_fitter_takes_either_algorithm(
    problem: dict[str, Any], algorithm: Any
) -> None:
    f = MorphableModelFitter(problem["model"], algorithm, n_samples=200)
    result = f.fit_from_shape(
        problem["image"], problem["landmarks"], focal_length=350.0, max_iters=2
    )
    assert isinstance(f.algorithm(False), algorithm)
    assert (result.texture_parameters is not None) == (
        algorithm is SimultaneousForwardAdditive
    )


def test_the_focal_length_is_a_fit_argument(problem: dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        MorphableModelFitter(problem["model"], with_focal_length=True)


def test_the_package_imports_without_menpo3d() -> None:
    # as without the 3d extra: nothing is imported into the package, and nothing fails
    code = (
        "import sys; sys.modules['menpo3d'] = None\n"
        "import menpofit.morphable_model as m\n"
        "assert not hasattr(m, 'MorphableModelFitter')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_model_with_a_diagonal_fits_at_its_scale_and_answers_in_the_image(
    problem: dict[str, Any],
) -> None:
    # the image is rescaled so the landmarks' diagonal is the model's, fitted, and the cameras mapped back
    from menpo.feature import no_op
    from menpo3d.morphablemodel import ColouredMorphableModel

    model = problem["model"]
    scaled_model = ColouredMorphableModel(
        model.shape_model, model.texture_model, model.landmarks, no_op, 40
    )
    f = problem["camera"].projection_transform.focal_length
    result = MorphableModelFitter(
        scaled_model, n_samples=None, data_weight=100.0, shape_prior_weight=1e-6, eps=0
    ).fit_from_shape(
        problem["image"], problem["landmarks"], focal_length=f, max_iters=10
    )
    # in the original image: the given focal length, and landmarks on the image's
    assert result.final_camera.projection_transform.focal_length == pytest.approx(f)
    assert result.image is not None and result.image.shape == problem["image"].shape
    assert (
        np.linalg.norm(
            result.final_shape.points - problem["landmarks"].points, axis=1
        ).max()
        < 0.1
    )
    # the same fit as the algorithm makes on the image rescaled by hand
    image = problem["image"].copy()
    image.landmarks["l"] = problem["landmarks"]
    image, transform = image.rescale_landmarks_to_diagonal_range(
        40, group="l", return_transform=True
    )
    scale = 1 / transform.h_matrix[0, 0]
    by_hand_fitter = MorphableModelFitter(
        scaled_model, n_samples=None, data_weight=100.0, shape_prior_weight=1e-6, eps=0
    )
    camera = by_hand_fitter.initial_camera(
        (image.shape[0], image.shape[1]), image.landmarks["l"], f * scale
    )
    by_hand = by_hand_fitter.algorithm(False).run(
        image, camera, image.landmarks["l"], max_iters=10
    )
    assert_allclose(result.shape_parameters[-1], by_hand.shape_parameters[-1])
    assert_allclose(
        result.final_shape.points * scale, by_hand.final_shape.points, atol=1e-9
    )


def test_the_initial_camera_is_for_the_shape_the_fit_starts_from(
    problem: dict[str, Any],
) -> None:
    # starting from the true shape, the camera from the landmarks puts them where they are
    result = fitter(problem).fit_from_shape(
        problem["image"],
        problem["landmarks"],
        focal_length=350.0,
        initial_shape_parameters=TRUE_W,
        max_iters=0,
    )
    error = np.linalg.norm(
        result.reconstructed_initial_shape.points - problem["landmarks"].points, axis=1
    )
    assert error.max() < 1e-3


def test_a_rescaled_camera_projects_into_the_rescaled_image() -> None:
    # factor times larger an image: every projected point is factor times further from pixel (0, 0), so the focal
    # length and the principal point (not at the image's centre here) both scale
    from menpo.shape import PointCloud
    from menpo.transform import Rotation, Translation
    from menpo3d.camera import PerspectiveCamera, PerspectiveProjection

    from menpofit.morphable_model.fitter import _rescaled_camera

    rs = np.random.RandomState(0)
    projection = PerspectiveProjection(
        500.0, (240, 320), principal_point=(100.0, 170.0)
    )
    camera = PerspectiveCamera(
        Rotation(np.eye(3)), Translation([0.0, 0.0, 10.0]), projection
    )
    points = PointCloud(rs.randn(20, 3))
    for factor in (0.5, 2.5):
        rescaled = _rescaled_camera(camera, factor)
        # (row, column) scale; the depth, the third column, does not
        assert_allclose(
            rescaled.apply(points).points[:, :2],
            factor * camera.apply(points).points[:, :2],
            rtol=1e-12,
        )
        assert_allclose(
            rescaled.apply(points).points[:, 2],
            camera.apply(points).points[:, 2],
            rtol=1e-12,
        )
    # the camera it was given is unchanged
    assert_allclose(camera.projection_transform.principal_point, [100.0, 170.0])
