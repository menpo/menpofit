"""MAP inference of the Lucas-Kanade AAM and ATM algorithms (``map_inference=True``).

The shape prior is on the shape parameters after the update: p + dp for a forward composition, p - dp for an
inverse one. It is not on the global (similarity) parameters, which place the shape in the image. It pulled
them towards zero, so every MAP fit left the face (errors of 7 to 1e10 face sizes), and the alternating
algorithms failed on a shape mismatch.
"""

from typing import Any

import numpy as np
import pytest

import menpo.io as mio
from menpofit.aam import HolisticAAM, LucasKanadeAAMFitter
from menpofit.aam.algorithm import lk
from menpofit.atm import HolisticATM, LucasKanadeATMFitter
from menpofit.atm import algorithm as atm_algorithm

GROUP = "PTS"
AAM_ALGORITHMS = [
    lk.WibergInverseCompositional,
    lk.WibergForwardCompositional,
    lk.SimultaneousInverseCompositional,
    lk.SimultaneousForwardCompositional,
    lk.AlternatingInverseCompositional,
    lk.AlternatingForwardCompositional,
    lk.ModifiedAlternatingInverseCompositional,
    lk.ModifiedAlternatingForwardCompositional,
    lk.ProjectOutInverseCompositional,
    lk.ProjectOutForwardCompositional,
]


@pytest.fixture(scope="module")
def images() -> list[Any]:
    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    return [image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)]


@pytest.fixture(scope="module")
def aam(images: list[Any]) -> HolisticAAM:
    return HolisticAAM(
        images,
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        max_shape_components=3,
        max_appearance_components=4,
        verbose=False,
    )


def aam_fitter(aam: HolisticAAM, cls: type) -> LucasKanadeAAMFitter:
    return LucasKanadeAAMFitter(aam, lk_algorithm_cls=cls, n_shape=3, n_appearance=4)


@pytest.mark.parametrize("cls", AAM_ALGORITHMS)
def test_a_map_fit_from_the_right_shape_stays_on_the_face(aam, images, cls):
    image = images[2]
    gt = image.landmarks[GROUP]
    fitter = aam_fitter(aam, cls)
    ml = fitter.fit_from_shape(image, gt, max_iters=10, gt_shape=gt)
    result = fitter.fit_from_shape(
        image, gt, max_iters=10, map_inference=True, gt_shape=gt
    )
    # a prior on the face's position pulled it towards the origin, hundreds of pixels away
    assert result.final_error() < max(2 * ml.final_error(), 0.05)


@pytest.mark.parametrize(
    "cls", [atm_algorithm.InverseCompositional, atm_algorithm.ForwardCompositional]
)
def test_an_atm_map_fit_from_the_right_shape_stays_on_the_face(images, cls):
    shapes = [i.landmarks[GROUP] for i in images]
    atm = HolisticATM(
        images[0],
        shapes,
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        max_shape_components=3,
        verbose=False,
    )
    fitter = LucasKanadeATMFitter(atm, lk_algorithm_cls=cls, n_shape=3)
    image = images[2]
    gt = image.landmarks[GROUP]
    ml = fitter.fit_from_shape(image, gt, max_iters=10, gt_shape=gt)
    result = fitter.fit_from_shape(
        image, gt, max_iters=10, map_inference=True, gt_shape=gt
    )
    assert result.final_error() < max(2 * ml.final_error(), 0.05)


@pytest.mark.parametrize("cls", AAM_ALGORITHMS)
def test_the_prior_is_on_the_shape_after_the_update(aam, cls):
    alg = aam_fitter(aam, cls).algorithms[0]
    p = alg.transform.as_vector()
    inverse = "InverseCompositional" in cls.__name__
    np.testing.assert_array_equal(alg._map_shape_parameters(), -p if inverse else p)
    # and not on the global parameters, which place the shape in the image
    n_global = alg.n - len(alg.interface.shape_model.eigenvalues)
    assert n_global == 4
    np.testing.assert_array_equal(alg.s2_inv_L[:n_global], 0)
    assert np.all(alg.s2_inv_L[n_global:] >= 0)


def test_a_map_fit_leaves_a_precomputed_hessian_as_it_was(aam, images):
    # the project-out inverse compositional algorithm keeps its Hessian; the prior was added to it in place at
    # every iteration, so each fit depended on the fits before it
    fitter = aam_fitter(aam, lk.ProjectOutInverseCompositional)
    alg = fitter.algorithms[0]
    hessian = alg.JQJ_m.copy()
    image = images[2]
    first = fitter.fit_from_shape(
        image, image.landmarks[GROUP], max_iters=5, map_inference=True
    )
    np.testing.assert_array_equal(alg.JQJ_m, hessian)
    second = fitter.fit_from_shape(
        image, image.landmarks[GROUP], max_iters=5, map_inference=True
    )
    np.testing.assert_array_equal(first.final_shape.points, second.final_shape.points)
