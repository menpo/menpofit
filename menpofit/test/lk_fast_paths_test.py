"""The faster ways the Lucas-Kanade AAM algorithms compute their steps give what the direct ways give.

Each test builds a tiny AAM (menpo's ``takeo``, greyscale and colour, with and without sub-sampling) and compares a
fast path with the computation it replaces: exactly where the arithmetic is the same, to rounding where it is not.
"""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import menpo.io as mio
from menpo.feature import gradient as fast_gradient
from menpo.image import MaskedImage
from menpofit.aam import HolisticAAM, LucasKanadeAAMFitter
from menpofit.aam.algorithm import lk

GROUP = "PTS"


@pytest.fixture(scope="module", params=["grey", "colour"])
def images(request: Any) -> list[Any]:
    image = mio.import_builtin_asset("takeo.ppm")
    if request.param == "grey":
        image = image.as_greyscale()
    return [image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)]


@pytest.fixture(scope="module", params=[None, 2])
def aam(images: list[Any], request: Any) -> tuple[HolisticAAM, Any]:
    model = HolisticAAM(
        images,
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        max_shape_components=3,
        max_appearance_components=4,
        verbose=False,
    )
    return model, request.param


def algorithm(aam: tuple[HolisticAAM, Any], cls: type, images: list[Any]) -> Any:
    model, sampling = aam
    fitter = LucasKanadeAAMFitter(
        model, lk_algorithm_cls=cls, n_shape=3, n_appearance=4, sampling=sampling
    )
    alg = fitter.algorithms[0]
    # a target away from the mean, as during a fit
    shape = alg.transform.target.copy()
    shape.points[:] += np.random.RandomState(0).randn(*shape.points.shape) * 0.5
    alg.transform.set_target(shape)
    return alg


def image_at_scale(images: list[Any]) -> Any:
    return images[2]


def test_masked_vector_is_the_vector_at_i_mask(aam, images):
    alg = algorithm(aam, lk.WibergInverseCompositional, images)
    itf = alg.interface
    for image in (
        itf.warp(image_at_scale(images)),
        alg._appearance_instance(np.ones(alg.m)),
    ):
        assert_array_equal(itf.masked_vector(image), image.as_vector()[itf.i_mask])


def test_the_warp_samples_where_warp_to_mask_does(aam, images):
    alg = algorithm(aam, lk.WibergInverseCompositional, images)
    itf = alg.interface
    image = image_at_scale(images)
    fast = itf.warp(image)
    direct = image.warp_to_mask(itf.template.mask, alg.transform, warp_landmarks=False)
    assert isinstance(fast, MaskedImage)
    assert_array_equal(fast.mask.pixels, direct.mask.pixels)
    # where to sample is a sum of the same barycentric terms in another order
    assert_allclose(fast.pixels, direct.pixels, rtol=0, atol=1e-10)


def test_the_gradient_is_zero_on_the_mask_boundary_as_before(aam, images):
    alg = algorithm(aam, lk.WibergInverseCompositional, images)
    itf = alg.interface
    for image in (
        itf.warp(image_at_scale(images)),
        alg._appearance_instance(np.ones(alg.m)),
    ):
        before = fast_gradient(image).set_boundary_pixels().as_vector()
        assert_array_equal(
            itf.gradient(image), before.reshape((2, image.n_channels, -1))
        )


def test_the_steepest_descent_images_are_as_before(aam, images):
    alg = algorithm(aam, lk.WibergInverseCompositional, images)
    itf = alg.interface
    nabla = itf.gradient(itf.warp(image_at_scale(images)))
    # the steepest descent images as they were computed, through the sampling mask's indices
    sampled = nabla[itf.nabla_mask].reshape(nabla.shape[:2] + (-1,))
    a = sampled[..., None] * alg.dW_dp[:, None, ...]
    before = np.zeros_like(a[0])
    for d in a:
        before += d
    assert_array_equal(
        itf.steepest_descent_images(nabla, alg.dW_dp),
        before.reshape((-1, before.shape[2])),
    )


def test_the_hessian_with_the_appearance_projected_out_is_that_of_project_out(
    aam, images
):
    alg = algorithm(aam, lk.WibergForwardCompositional, images)
    rng = np.random.RandomState(1)
    J = rng.randn(len(alg.pinv_A_m.T), alg.n)
    e = rng.randn(len(alg.pinv_A_m.T))
    H, Je = alg._projected_out_hessian_and_Je(J, e)
    QJ = alg.project_out(J)
    assert_allclose(H, QJ.T.dot(J), rtol=1e-9, atol=1e-9)
    assert_allclose(Je, QJ.T.dot(e), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "cls, product",
    [
        (lk.WibergInverseCompositional, lambda alg, J, c: alg._pinv_A_m_J(J, c)),
        (lk.SimultaneousInverseCompositional, lambda alg, J, c: alg._A_m_T_J(J)),
    ],
)
def test_the_precomputed_products_with_the_jacobian_are_the_products(
    aam, images, cls, product
):
    alg = algorithm(aam, cls, images)
    c = np.random.RandomState(2).randn(alg.m) * np.sqrt(
        alg.appearance_model.eigenvalues
    )
    alg.c = c
    alg.a = alg._appearance_instance(c)
    # a fit's warped image, which the inverse algorithms do not linearise
    alg.i = alg.a
    J = alg._compute_jacobian()
    left = alg.pinv_A_m if cls is lk.WibergInverseCompositional else alg.A_m.T
    precomputed = product(alg, J, c)
    assert (
        alg._P is not None
        if cls is lk.WibergInverseCompositional
        else alg._AJ is not None
    )
    assert_allclose(
        precomputed, left.dot(J), rtol=1e-9, atol=1e-9 * np.abs(left.dot(J)).max()
    )


@pytest.mark.parametrize(
    "cls",
    [
        lk.WibergInverseCompositional,
        lk.WibergForwardCompositional,
        lk.SimultaneousInverseCompositional,
        lk.SimultaneousForwardCompositional,
        lk.AlternatingInverseCompositional,
        lk.ModifiedAlternatingInverseCompositional,
        lk.ProjectOutInverseCompositional,
        lk.ProjectOutForwardCompositional,
    ],
)
def test_every_algorithm_fits(aam, images, cls):
    model, sampling = aam
    fitter = LucasKanadeAAMFitter(
        model, lk_algorithm_cls=cls, n_shape=3, n_appearance=4, sampling=sampling
    )
    image = images[2]
    result = fitter.fit_from_shape(image, image.landmarks[GROUP], max_iters=3)
    assert np.all(np.isfinite(result.final_shape.points))


# ----- patch AAMs -----


@pytest.fixture(scope="module", params=[None, "sampled"])
def patch_aam(images: list[Any], request: Any) -> tuple[Any, Any]:
    from menpofit.aam import PatchAAM

    model = PatchAAM(
        images,
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        patch_shape=(5, 5),
        max_shape_components=3,
        max_appearance_components=4,
        verbose=False,
    )
    sampling = None
    if request.param == "sampled":
        sampling = np.zeros((5, 5), dtype=bool)
        sampling[::2, ::2] = True
    return model, sampling


def patch_algorithm(patch_aam: tuple[Any, Any], cls: type) -> Any:
    model, sampling = patch_aam
    fitter = LucasKanadeAAMFitter(
        model, lk_algorithm_cls=cls, n_shape=3, n_appearance=4, sampling=sampling
    )
    return fitter.algorithms[0]


def test_the_patch_gradient_is_that_of_each_patch(patch_aam, images):
    alg = patch_algorithm(patch_aam, lk.WibergInverseCompositional)
    itf = alg.interface
    warped = itf.warp(images[2])
    before = fast_gradient(warped.pixels.reshape((-1,) + itf.patch_shape))
    assert_array_equal(itf.gradient(warped), before.reshape((2,) + warped.pixels.shape))


def test_the_patch_steepest_descent_images_are_as_before(patch_aam, images):
    alg = patch_algorithm(patch_aam, lk.WibergInverseCompositional)
    itf = alg.interface
    nabla = itf.gradient(itf.warp(images[2]))
    sampled = nabla[itf.gradient_mask].reshape(nabla.shape[:-2] + (-1,))
    a = sampled[..., None] * alg.dW_dp[..., None, None, None, :]
    before = np.zeros_like(a[0])
    for d in a:
        before += d
    assert_array_equal(
        itf.steepest_descent_images(nabla, alg.dW_dp),
        before.reshape((-1, before.shape[-1])),
    )


def test_the_patch_products_with_the_steepest_descent_images_are_the_products(
    patch_aam, images
):
    alg = patch_algorithm(patch_aam, lk.WibergInverseCompositional)
    itf = alg.interface
    nablas = np.stack([itf.gradient(itf.warp(image)) for image in images[:3]])
    products = itf._left_products_with_steepest_descent_images(
        alg.pinv_A_m, nablas, alg.dW_dp
    )
    for nabla, product in zip(nablas, products):
        direct = alg.pinv_A_m.dot(itf.steepest_descent_images(nabla, alg.dW_dp))
        assert_allclose(product, direct, rtol=1e-9, atol=1e-12 * np.abs(direct).max())


@pytest.mark.parametrize(
    "cls, product",
    [
        (lk.WibergInverseCompositional, lambda alg, J, c: alg._pinv_A_m_J(J, c)),
        (lk.SimultaneousInverseCompositional, lambda alg, J, c: alg._A_m_T_J(J)),
    ],
)
def test_the_precomputed_patch_products_with_the_jacobian_are_the_products(
    patch_aam, cls, product
):
    alg = patch_algorithm(patch_aam, cls)
    c = np.random.RandomState(2).randn(alg.m) * np.sqrt(
        alg.appearance_model.eigenvalues
    )
    alg.c = c
    alg.a = alg._appearance_instance(c)
    # a fit's warped image, which the inverse algorithms do not linearise
    alg.i = alg.a
    J = alg._compute_jacobian()
    left = alg.pinv_A_m if cls is lk.WibergInverseCompositional else alg.A_m.T
    assert_allclose(
        product(alg, J, c),
        left.dot(J),
        rtol=1e-9,
        atol=1e-9 * np.abs(left.dot(J)).max(),
    )


@pytest.mark.parametrize(
    "cls",
    [
        lk.WibergInverseCompositional,
        lk.WibergForwardCompositional,
        lk.SimultaneousInverseCompositional,
        lk.AlternatingInverseCompositional,
        lk.ProjectOutInverseCompositional,
        lk.ProjectOutForwardCompositional,
    ],
)
def test_every_algorithm_fits_a_patch_aam(patch_aam, images, cls):
    model, sampling = patch_aam
    fitter = LucasKanadeAAMFitter(
        model, lk_algorithm_cls=cls, n_shape=3, n_appearance=4, sampling=sampling
    )
    image = images[2]
    result = fitter.fit_from_shape(image, image.landmarks[GROUP], max_iters=3)
    assert np.all(np.isfinite(result.final_shape.points))


def test_the_patch_products_of_the_jacobian_are_the_products(patch_aam, images):
    alg = patch_algorithm(patch_aam, lk.WibergForwardCompositional)
    itf = alg.interface
    J = itf.steepest_descent_images(itf.gradient(itf.warp(images[2])), alg.dW_dp)
    for left in (alg.pinv_A_m, alg.A_m_T):
        direct = left.dot(J)
        assert_allclose(
            itf.left_product(left, J),
            direct,
            rtol=1e-9,
            atol=1e-12 * np.abs(direct).max(),
        )
    gram = J.T.dot(J)
    assert_allclose(
        itf.jacobian_gram(J), gram, rtol=1e-9, atol=1e-12 * np.abs(gram).max()
    )
    # a Jacobian the interface did not make is multiplied as it is
    other = J.copy()
    assert_array_equal(itf.jacobian_gram(other), other.T.dot(other))
    assert_array_equal(itf.left_product(alg.pinv_A_m, other), alg.pinv_A_m.dot(other))
