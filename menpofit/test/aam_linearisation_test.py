"""What each compositional AAM and ATM algorithm linearises, and how it updates its warp."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import binary_erosion, gaussian_filter

import menpo.io as mio
import menpofit.aam as aam
import menpofit.atm as atm
from menpofit.aam.algorithm import lk
from menpofit.aam.algorithm.linearisation import (
    LinearisedTemplate,
    LinearisedWarpedImage,
)


class Interface(object):
    # records what the linearisations ask of an interface (a stand-in, so typed Any where it is passed)
    def __init__(self):
        self.composed = []
        self.K = np.arange(9.0).reshape(3, 3)

    def gradient(self, image):
        return np.asarray(image, dtype=float) * 2

    def steepest_descent_images(self, nabla, dW_dp):
        return nabla[:, None] * dW_dp

    def compose_warp(self, dp):
        self.composed.append(dp)

    def parameter_jacobian(self):
        return self.K


def test_every_algorithm_says_what_it_linearises():
    for module, names in (
        (
            aam,
            [
                f"{family}{{}}Compositional"
                for family in (
                    "ProjectOut",
                    "Simultaneous",
                    "Alternating",
                    "ModifiedAlternating",
                    "Wiberg",
                )
            ],
        ),
        (atm, ["{}Compositional"]),
    ):
        for name in names:
            forward = getattr(module, name.format("Forward"))
            inverse = getattr(module, name.format("Inverse"))
            assert isinstance(forward.linearisation, LinearisedWarpedImage)
            assert isinstance(inverse.linearisation, LinearisedTemplate)


def test_the_forward_algorithms_linearise_the_warped_image_and_compose_with_the_increment():
    interface: Any = Interface()
    linearisation = LinearisedWarpedImage()
    image: Any = [1.0, 2.0]
    template: Any = [5.0, 7.0]
    dW_dp = np.array([1.0, -1.0, 3.0])
    assert linearisation.linearised(image, template) is image
    J = linearisation.steepest_descent_images(interface, image, template, dW_dp)
    assert_array_equal(J, np.array([[2.0, -2.0, 6.0], [4.0, -4.0, 12.0]]))
    dp = np.array([0.5, -1.0, 2.0])
    linearisation.compose_warp(interface, dp)
    assert_array_equal(interface.composed[0], dp)
    assert_array_equal(linearisation.parameter_jacobian(interface), interface.K)


def test_the_inverse_algorithms_linearise_the_template_and_compose_with_the_inverse():
    # the error is the warped image less the template, so the template's gradient enters it negated; and the
    # inverse of the increment's warp is, to first order, the warp of the negated increment
    interface: Any = Interface()
    linearisation = LinearisedTemplate()
    image: Any = [1.0, 2.0]
    template: Any = [5.0, 7.0]
    dW_dp = np.array([1.0, -1.0, 3.0])
    assert linearisation.linearised(image, template) is template
    J = linearisation.steepest_descent_images(interface, image, template, dW_dp)
    assert_array_equal(J, -np.array([[10.0, -10.0, 30.0], [14.0, -14.0, 42.0]]))
    dp = np.array([0.5, -1.0, 2.0])
    linearisation.compose_warp(interface, dp)
    assert_array_equal(interface.composed[0], -dp)
    assert_array_equal(linearisation.parameter_jacobian(interface), -interface.K)


# ---- the algorithms, on real models: their Jacobian and parameter Jacobian against what their update does ----

GROUP = "PTS"
# the steps of the central differences: of the parameters, which are exact to first order; and of the error,
# over which OpenCV's warps (when installed) round where they sample to 1/32 of a pixel: a step must move the warp
# by far more than that
H_PARAMETERS = 1e-3
H_ERROR = 0.2


@pytest.fixture(scope="module")
def images() -> list[Any]:
    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    image.pixels[0] = gaussian_filter(image.pixels[0], 2.0)
    return [image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)]


@pytest.fixture(scope="module")
def models(images: list[Any]) -> dict[str, Any]:
    kw: dict[str, Any] = dict(
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        max_shape_components=3,
        verbose=False,
    )
    return {
        "holistic": aam.HolisticAAM(images, max_appearance_components=4, **kw),
        "linear": aam.LinearAAM(images, max_appearance_components=4, **kw),
        "patch": aam.PatchAAM(
            images, patch_shape=(9, 9), max_appearance_components=4, **kw
        ),
        "atm": atm.HolisticATM(images[2], [im.landmarks[GROUP] for im in images], **kw),
    }


AAM_CLASSES = [
    getattr(lk, f"{family}{direction}Compositional")
    for family in (
        "ProjectOut",
        "Simultaneous",
        "Alternating",
        "ModifiedAlternating",
        "Wiberg",
    )
    for direction in ("Forward", "Inverse")
]


def placed(models: dict[str, Any], images: list[Any], name: str, cls: Any) -> Any:
    # the algorithm, its warp on the face of the image (away from the model's mean shape), as during a fit
    if name == "atm":
        alg = atm.LucasKanadeATMFitter(
            models[name], lk_algorithm_cls=cls, n_shape=3
        ).algorithms[0]
    else:
        alg = aam.LucasKanadeAAMFitter(
            models[name], lk_algorithm_cls=cls, n_shape=3, n_appearance=4
        ).algorithms[0]
    shape = images[2].landmarks[GROUP].copy()
    shape.points[:] += np.random.RandomState(0).randn(*shape.points.shape) * 0.5
    alg.transform.set_target(shape)
    return alg


def updated(alg: Any, dp: Any, image: Any, template: Any, h: float) -> tuple[Any, Any]:
    # the central differences of the error (the warped image less the template) and of the parameters as the
    # algorithm's own update moves them by +-h dp
    p0 = alg.transform.as_vector().copy()
    out = []
    for s in (1, -1):
        alg.transform._from_vector_inplace(p0)
        alg.dp = s * h * dp
        alg._update_warp()
        itf = alg.interface
        error = itf.masked_vector(itf.warp(image)) - itf.masked_vector(template)
        out.append((error, alg.transform.as_vector().copy()))
    alg.transform._from_vector_inplace(p0)
    (e1, p1), (e2, p2) = out
    return (e1 - e2) / (2 * h), (p1 - p2) / (2 * h)


@pytest.mark.parametrize(
    "name, cls",
    [(name, cls) for name in ("holistic", "linear", "patch") for cls in AAM_CLASSES]
    + [("atm", atm.ForwardCompositional), ("atm", atm.InverseCompositional)],
)
def test_the_update_moves_the_parameters_by_the_parameter_jacobian(
    models, images, name, cls
):
    # K, which the MAP inference uses, is the first order change of the parameters by the algorithm's own update
    alg = placed(models, images, name, cls)
    template = alg.template if name == "atm" else alg.a_bar
    dp = np.random.RandomState(2).randn(alg.n)
    _, dparams = updated(alg, dp, images[2], template, H_PARAMETERS)
    assert_allclose(alg._map_parameter_jacobian() @ dp, dparams, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "cls", AAM_CLASSES + [atm.ForwardCompositional, atm.InverseCompositional]
)
def test_the_jacobian_predicts_what_the_update_does_to_the_error(models, images, cls):
    # the steepest descent images each algorithm solves with, times an increment, against the change of the error
    # under the algorithm's own update by it: the same to the accuracy of the warped image's gradient (bilinear
    # sampling, central differences at the template's resolution), so compared by correlation inside the mask. A
    # wrong sign gives about -0.93, the wrong image or Jacobian far less than the 0.92-0.95 these give.
    name = "atm" if cls.__module__.startswith("menpofit.atm") else "holistic"
    alg = placed(models, images, name, cls)
    itf = alg.interface
    image = images[2]
    i = itf.warp(image)
    if name == "atm":
        template = alg.template
    elif issubclass(cls, lk.ProjectOut):
        # the project-out algorithms linearise the mean appearance
        template = alg.a_bar
    else:
        c = np.random.RandomState(1).randn(alg.m) * np.sqrt(
            alg.appearance_model.eigenvalues
        )
        template = alg._appearance_instance(c * 0.5)
    if isinstance(alg.linearisation, LinearisedWarpedImage):
        # the template, which is so like the image here that its gradient would do almost as well, scrambled: a
        # forward algorithm must not use it
        template = template.copy()
        inside = template.mask.pixels[0]
        template.pixels[:, inside] = (
            np.random.RandomState(3).permutation(template.pixels[:, inside].T).T
        )
    if issubclass(
        cls, (lk.ProjectOut, atm.ForwardCompositional, atm.InverseCompositional)
    ):
        # these take the Jacobian in their solve or precomputation, from their linearisation
        J = alg.linearisation.steepest_descent_images(itf, i, template, alg.dW_dp)
    else:
        alg.i, alg.a = i, template
        J = alg._compute_jacobian()
    dp = np.random.RandomState(2).randn(alg.n)
    de, _ = updated(alg, dp, image, template, H_ERROR)
    mask = itf.template.mask.pixels[0]
    inner = binary_erosion(mask, iterations=2)[mask]
    assert np.corrcoef((J @ dp)[inner], de[inner])[0, 1] > 0.85
