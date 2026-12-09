from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from menpo.image import Image
from menpo.shape import ColouredTriMesh, PointCloud, TriMesh
from menpo.transform import Rotation, Translation
from numpy.testing import assert_allclose

from menpo.feature import no_op
from menpo.model import PCAModel, PCAVectorModel
from menpo3d.camera import PerspectiveCamera, PerspectiveProjection
from menpo3d.morphablemodel import ColouredMorphableModel
from menpo3d.rasterize.base import (
    rasterize_mesh_from_barycentric_coordinate_images,
)
from menpo3d.rasterize.cpu import rasterize_barycentric_coordinate_images

from menpofit.morphable_model.algorithm.lk import (
    ProjectOutForwardAdditive,
    SimultaneousForwardAdditive,
)
from menpofit.morphable_model.algorithm.system import NormalEquations
from menpofit.morphable_model.derivatives import update_camera

IMAGE_SHAPE = (100, 100)


def orthonormal_rows(rng: Any, n: int, d: int) -> Any:
    q, _ = np.linalg.qr(rng.randn(d, n))
    return q.T


def make_model() -> ColouredMorphableModel:
    # a bumpy patch with smooth colour patterns (so the image has gradients), smooth shape and texture modes
    rng = np.random.RandomState(0)
    grid = TriMesh.init_2d_grid((25, 25))
    xy = (grid.points - 12) * 0.008
    z = 0.01 * np.sin(xy[:, 0] * 30) * np.cos(xy[:, 1] * 25)
    mean = TriMesh(np.column_stack([xy, z]), trilist=grid.trilist)
    n = mean.n_points
    modes = []
    for fx, fy in [(10, 0), (0, 12), (8, 8), (15, -5)]:
        m = np.zeros((n, 3))
        m[:, 2] = np.sin(xy[:, 0] * fx + xy[:, 1] * fy + 0.3)
        m[:, 0] = 0.3 * np.cos(xy[:, 1] * (fx + 3))
        modes.append(m.ravel())
    components = np.linalg.qr(np.array(modes).T)[0].T
    shape = PCAModel.init_from_components(components, np.full(4, 1e-4), mean, 50, True)
    colours = np.stack(
        [
            0.5 + 0.3 * np.sin(xy[:, 0] * 60),
            0.5 + 0.3 * np.cos(xy[:, 1] * 50),
            0.5 + 0.2 * np.sin((xy[:, 0] + xy[:, 1]) * 40),
        ],
        axis=1,
    )
    t_components = orthonormal_rows(rng, 3, 3 * n)
    texture = PCAVectorModel.init_from_components(
        t_components, np.full(3, 0.5), colours.ravel(), 50, True
    )
    landmark_vertices = np.array(
        [0, 24, 600, 624, 312, 100, 150, 200, 420, 480, 530, 77]
    )
    return ColouredMorphableModel(
        shape, texture, PointCloud(mean.points[landmark_vertices]), no_op, None
    )


def make_camera() -> PerspectiveCamera:
    turn = Rotation.init_from_3d_ccw_angle_around_x(175).compose_before(
        Rotation.init_from_3d_ccw_angle_around_y(8)
    )
    return PerspectiveCamera(
        Rotation(turn.h_matrix[:3, :3]),
        Translation(np.array([0.0, 0.0, 1.0])),
        PerspectiveProjection(350.0, IMAGE_SHAPE),
    )


def render(
    model: ColouredMorphableModel, shape_w: Any, texture_w: Any, camera: Any
) -> tuple[Image, PointCloud]:
    instance = model.shape_model.instance(shape_w, normalized_weights=True)
    colours = model.texture_model.instance(texture_w, normalized_weights=True).reshape(
        -1, 3
    )
    in_image = camera.apply(
        ColouredTriMesh(instance.points, trilist=instance.trilist, colours=colours)
    )
    bc, ti = rasterize_barycentric_coordinate_images(in_image, IMAGE_SHAPE)
    rendered = rasterize_mesh_from_barycentric_coordinate_images(in_image, bc, ti)
    pixels = np.full((3,) + IMAGE_SHAPE, 0.5)
    pixels[:, bc.mask.pixels[0]] = rendered.pixels[:, bc.mask.pixels[0]]
    landmarks = PointCloud(in_image.points[model.model_landmarks_index][:, :2])
    return Image(pixels), landmarks


@pytest.fixture(scope="module")
def problem() -> dict[str, Any]:
    model = make_model()
    camera = make_camera()
    shape_w = np.array([0.8, -0.6, 0.5, -0.4])
    texture_w = np.array([0.6, -0.5, 0.4])
    image, landmarks = render(model, shape_w, texture_w, camera)
    start = update_camera(camera, np.array([0.01, -0.01, 0.015, 0.004, -0.003, 0.02]))
    return dict(
        model=model,
        camera=camera,
        shape_w=shape_w,
        texture_w=texture_w,
        image=image,
        landmarks=landmarks,
        start=start,
    )


def landmark_error(result: Any, landmarks: PointCloud, i: int = -1) -> float:
    # the projected model landmarks: the start (reconstructed from the initial camera) or the end
    shape = result.reconstructed_initial_shape if i == 0 else result.final_shape
    return float(np.linalg.norm(shape.points - landmarks.points, axis=1).mean())


@pytest.mark.parametrize(
    "algorithm", [ProjectOutForwardAdditive, SimultaneousForwardAdditive]
)
def test_a_fit_recovers_the_shape_and_the_camera(
    problem: dict[str, Any], algorithm: Any
) -> None:
    # weak priors: the answer is the minimum
    kwargs: dict[str, Any] = (
        {"texture_prior_weight": 1e-6}
        if algorithm is SimultaneousForwardAdditive
        else {}
    )
    alg = algorithm(
        problem["model"],
        n_samples=None,
        data_weight=100.0,
        shape_prior_weight=1e-6,
        eps=0,
        **kwargs,
    )
    result = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=8,
        initial_camera=problem["start"],
    )
    assert landmark_error(result, problem["landmarks"], 0) > 1
    assert landmark_error(result, problem["landmarks"]) < 0.05
    assert_allclose(result.shape_parameters[-1], problem["shape_w"], atol=0.01)
    if algorithm is SimultaneousForwardAdditive:
        assert result.texture_parameters is not None
        assert_allclose(result.texture_parameters[-1], problem["texture_w"], atol=0.01)


def test_the_texture_alone_moves_the_fit_towards_the_answer(
    problem: dict[str, Any],
) -> None:
    # no landmark term: only the image term (and a weak prior) drives the fit
    alg = ProjectOutForwardAdditive(
        problem["model"],
        n_samples=None,
        landmarks_weight=0.0,
        shape_prior_weight=1e-6,
        eps=0,
    )
    result = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=10,
        return_costs=True,
        initial_camera=problem["start"],
    )
    assert landmark_error(result, problem["landmarks"]) < 0.25 * landmark_error(
        result, problem["landmarks"], 0
    )
    assert result.costs is not None and result.cost_terms is not None
    assert result.costs[-1] < 0.25 * result.costs[0]
    assert set(result.cost_terms[0]) == {"texture", "shape_prior"}


def test_the_result_records_every_iteration(problem: dict[str, Any]) -> None:
    alg = SimultaneousForwardAdditive(problem["model"], n_samples=300, eps=0)
    result = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=3,
        return_costs=True,
        initial_camera=problem["start"],
    )
    assert result.n_iters == 3
    assert result.costs is not None and result.cost_terms is not None
    assert (
        len(result.shape_parameters)
        == len(result.cameras)
        == len(result.costs)
        == len(result.cost_terms)
        == 4
    )
    assert result.texture_parameters is not None and len(result.texture_parameters) == 4
    assert set(result.cost_terms[0]) == {
        "texture",
        "landmarks",
        "shape_prior",
        "texture_prior",
    }
    assert result.costs[0] == pytest.approx(sum(result.cost_terms[0].values()))
    assert result.final_mesh.n_points == problem["model"].shape_model.mean().n_points
    # the same seed draws the same points: the same fit
    again = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=3,
        initial_camera=problem["start"],
    )
    assert_allclose(again.shape_parameters[-1], result.shape_parameters[-1])


def test_a_fit_stops_when_the_landmarks_stop_moving(problem: dict[str, Any]) -> None:
    alg = ProjectOutForwardAdditive(problem["model"], n_samples=None, eps=0.5)
    result = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=20,
        return_costs=True,
        initial_camera=problem["start"],
    )
    assert result.n_iters < 20
    assert result.costs is not None and len(result.costs) == result.n_iters + 1


def test_the_image_must_have_the_texture_channels(problem: dict[str, Any]) -> None:
    alg = ProjectOutForwardAdditive(problem["model"])
    with pytest.raises(ValueError):
        alg.run(
            Image(np.zeros((1,) + IMAGE_SHAPE)),
            problem["landmarks"],
            initial_camera=problem["start"],
        )


def test_costs_come_only_when_asked_for(problem: dict[str, Any]) -> None:
    # as menpofit's other fitters: return_costs
    alg = ProjectOutForwardAdditive(problem["model"], n_samples=200, eps=0)
    result = alg.run(
        problem["image"],
        problem["landmarks"],
        max_iters=2,
        initial_camera=problem["start"],
    )
    assert result.costs is None and result.cost_terms is None
    assert len(result.shape_parameters) == 3


def test_the_initial_camera_is_estimated_from_the_landmarks(
    problem: dict[str, Any],
) -> None:
    alg = ProjectOutForwardAdditive(problem["model"], n_samples=200, eps=0)
    f = problem["camera"].projection_transform.focal_length
    result = alg.run(
        problem["image"], problem["landmarks"], max_iters=0, focal_length=f
    )
    expected = alg.initial_camera(IMAGE_SHAPE, problem["landmarks"], f)
    assert_allclose(result.initial_camera.as_vector(), expected.as_vector())
    with pytest.raises(ValueError):
        alg.run(
            problem["image"],
            problem["landmarks"],
            initial_camera=problem["start"],
            focal_length=f,
        )


def test_a_prior_can_weigh_each_parameter() -> None:
    v = np.array([1.0, -2.0, 0.5])
    one = NormalEquations({"a": 3})
    one.add_prior(np.array([1.0, 3.0, 0.5]), "a", v)
    each = NormalEquations({"a": 3})
    for j, w in enumerate([1.0, 3.0, 0.5]):
        e = np.zeros(3)
        e[j] = 1
        each.add(w, np.array([v[j]]), {"a": e[None]})
    assert_allclose(one.H, each.H)
    assert_allclose(one.g, each.g)
    assert one.cost == pytest.approx(each.cost)


def test_project_out_is_the_simultaneous_step_with_the_texture_eliminated(
    problem: dict[str, Any],
) -> None:
    # with no prior on the texture, minimising over the texture's weights first leaves the projected-out problem,
    # so both give the same shape and camera step
    rng = np.random.RandomState(7)
    n, n_shape, n_camera, n_texture = 60, 4, 6, 3
    r = rng.randn(n)
    J = {"shape": rng.randn(n, n_shape), "camera": rng.randn(n, n_camera)}
    basis = rng.randn(n, n_texture) * [1.0, 2.0, 0.5]
    model = problem["model"]
    steps = []
    for algorithm in (ProjectOutForwardAdditive, SimultaneousForwardAdditive):
        alg = algorithm(model)
        blocks = {"shape": n_shape, "camera": n_camera}
        texture = None
        if algorithm is SimultaneousForwardAdditive:
            blocks["texture"] = n_texture
            texture = rng.randn(n_texture)
        system = NormalEquations(blocks)
        alg._add_texture(system, r, J, basis, texture)
        system.add_prior(0.1, "shape", np.zeros(n_shape))
        system.add_prior(0.1, "camera", np.zeros(n_camera))
        steps.append(system.solve())
    for block in ("shape", "camera"):
        assert_allclose(steps[0][block], steps[1][block], atol=1e-10)


def test_the_shape_model_must_be_a_pca_model(problem: dict[str, Any]) -> None:
    model = make_model()
    setattr(model, "shape_model", object())
    with pytest.raises(TypeError):
        ProjectOutForwardAdditive(model)
