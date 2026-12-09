from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.image import Image
from menpo.shape import PointCloud
from menpo.transform import Affine, NonUniformScale, Translation, UniformScale
from menpo3d.morphablemodel import ColouredMorphableModel

from menpofit.morphable_model import (
    MorphableModelFitter,
    MorphableModelFitterResult,
    ProjectOutForwardAdditive,
    SimultaneousForwardAdditive,
)
from menpofit.fitter import align_shape_with_bounding_box
from menpofit.morphable_model.algorithm import system
from menpofit.morphable_model.result import camera_in_image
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
    assert isinstance(result, MorphableModelFitterResult)
    assert not result.diverged
    assert result.final_camera.projection_transform.focal_length == pytest.approx(f)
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
    # (mapped back to the image by a transform estimated from the landmarks: 1 to rounding)
    assert result.initial_camera.projection_transform.focal_length == pytest.approx(100)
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
        return_costs=True,
    )
    assert isinstance(result, MorphableModelFitterResult)
    assert result.n_iters == 4
    # the given landmarks, then the projected model landmarks at the start and after each iteration
    assert len(result.shapes) == 1 + 5
    assert_allclose(result.shapes[0].points, problem["landmarks"].points)
    assert (
        len(result.shape_parameters)
        == len(result.cameras)
        == len(result.costs or [])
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
        problem["image"],
        problem["landmarks"],
        focal_length=350.0,
        max_iters=5,
        return_costs=True,
    )
    assert result.diverged
    # it ends where it started, before the step
    assert result.n_iters == 0
    assert result.costs is not None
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
    assert isinstance(f.algorithm, algorithm)
    assert (result.texture_parameters is not None) == (
        algorithm is SimultaneousForwardAdditive
    )


def with_diagonal(
    model: ColouredMorphableModel, diagonal: int
) -> ColouredMorphableModel:
    return ColouredMorphableModel(
        model.shape_model,
        model.texture_model,
        model.landmarks,
        model.holistic_features,
        diagonal,
    )


def diagonal_of(landmarks: PointCloud) -> float:
    return float(np.linalg.norm(np.ptp(landmarks.points, axis=0)))


def test_a_rescaled_image_is_fitted_at_the_models_scale_and_mapped_back(
    problem: dict[str, Any],
) -> None:
    # the model's diagonal is that of the problem's landmarks: a larger image is fitted at the problem's scale, and
    # the result is in the larger image
    model = with_diagonal(problem["model"], round(diagonal_of(problem["landmarks"])))
    image = problem["image"].copy()
    image.landmarks["lms"] = problem["landmarks"]
    # not square: Image.rescale would scale its rows and columns a little differently, and a camera has one focal
    # length
    larger = image.crop([0, 0], [100, 80]).rescale(1.5)
    # the true focal length in the larger image (its landmarks are scaled by about 1.5)
    scale = diagonal_of(larger.landmarks["lms"]) / diagonal_of(problem["landmarks"])
    f = problem["camera"].projection_transform.focal_length
    kwargs: dict[str, Any] = dict(
        n_samples=None, data_weight=100.0, shape_prior_weight=1e-6, eps=0
    )
    result = MorphableModelFitter(model, **kwargs).fit_from_shape(
        larger, larger.landmarks["lms"], focal_length=scale * f, max_iters=10
    )
    assert result.image is not None and result.image.shape == larger.shape
    # the cameras are of the larger image: they project the model's landmarks onto the result's shapes, exactly
    for i in range(len(result.cameras)):
        projected = result.mesh_in_image(i).points[model.model_landmarks_index][:, :2]
        assert_allclose(projected, result.shapes[i + 1].points, atol=1e-8)
    assert result.final_camera.projection_transform.focal_length == pytest.approx(
        scale * f
    )
    # the fit is that of the larger image brought to the model's scale, fitted as it is
    fitter_ = MorphableModelFitter(model, **kwargs)
    at_scale = fitter_._rescale_to_reference(larger, "lms")
    assert at_scale.shape != larger.shape
    # (the model's diagonal is a whole number, a little off that of the problem's landmarks)
    at_scale_f = (
        f * diagonal_of(at_scale.landmarks["lms"]) / diagonal_of(problem["landmarks"])
    )
    direct = MorphableModelFitter(problem["model"], **kwargs).fit_from_shape(
        at_scale, at_scale.landmarks["lms"], focal_length=at_scale_f, max_iters=10
    )
    assert_allclose(result.shape_parameters[-1], direct.shape_parameters[-1], rtol=1e-6)


def test_a_camera_is_mapped_exactly_by_a_scale_and_a_translation(
    problem: dict[str, Any],
) -> None:
    camera = problem["camera"]
    transform = UniformScale(0.7, 2).compose_before(Translation([3.0, -5.0]))
    mapped = camera_in_image(camera, transform)
    points = problem["model"].shape_model.mean()
    assert_allclose(
        mapped.apply(points).points[:, :2],
        transform.apply(PointCloud(camera.apply(points).points[:, :2])).points,
        atol=1e-9,
    )
    assert camera.projection_transform.focal_length == 350.0  # unchanged
    with pytest.raises(ValueError):
        camera_in_image(camera, NonUniformScale([1.0, 2.0]))
    with pytest.raises(ValueError):
        camera_in_image(camera, Affine(np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])))


def test_a_fit_from_a_bounding_box(problem: dict[str, Any]) -> None:
    # as an AAM fitter's: the reference shape (the model's landmarks from the front) aligned with the box
    fitter_ = fitter(problem)
    box = problem["landmarks"].bounding_box()
    result = fitter_.fit_from_bb(
        problem["image"],
        box,
        focal_length=350.0,
        max_iters=10,
        gt_shape=problem["landmarks"],
    )
    assert fitter_.reference_shape is not None
    start = align_shape_with_bounding_box(fitter_.reference_shape, box)
    assert result.initial_shape is not None
    assert_allclose(result.initial_shape.points, start.points, atol=1e-9)
    assert not result.diverged
    assert result.final_error() < 0.5 * result.initial_error()
    # the box gives no landmarks to fit to: the landmark term is left out
    costs = fitter_.fit_from_bb(
        problem["image"], box, focal_length=350.0, max_iters=1, return_costs=True
    )
    assert costs.cost_terms is not None and "landmarks" not in costs.cost_terms[0]


def test_the_image_is_given_as_it_is(problem: dict[str, Any]) -> None:
    # the model's features are computed by the fitter
    calls = []

    def features(image: Image) -> Image:
        calls.append(image.shape)
        return image

    model = problem["model"]
    model = ColouredMorphableModel(
        model.shape_model, model.texture_model, model.landmarks, features, None
    )
    MorphableModelFitter(model, n_samples=50).fit_from_shape(
        problem["image"], problem["landmarks"], focal_length=350.0, max_iters=1
    )
    assert calls == [problem["image"].shape]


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
