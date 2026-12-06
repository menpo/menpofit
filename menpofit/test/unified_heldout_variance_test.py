"""The unified AAM-CLM weighs its AAM term by the held-out residual's tempered variance."""

from typing import Any

import numpy as np
import pytest

import menpo.io as mio
from menpo.shape import PointCloud
from menpofit.unified_aam_clm import UnifiedAAMCLM, UnifiedAAMCLMFitter
from menpofit.unified_aam_clm import algorithm as ua

GROUP = "PTS"


@pytest.fixture(scope="module")
def images() -> list[Any]:
    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    images = [
        image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)
    ]
    # the rotations alone have one shape up to a similarity (no shape noise for the CLM term): vary it
    rng = np.random.RandomState(0)
    for i in images:
        points = i.landmarks[GROUP].points
        i.landmarks[GROUP] = PointCloud(points + rng.randn(*points.shape))
    return images


@pytest.fixture(scope="module")
def model(images: list[Any]) -> UnifiedAAMCLM:
    return UnifiedAAMCLM(
        images,
        group=GROUP,
        scales=(1.0,),
        diagonal=50,
        patch_shape=(9, 9),
        max_shape_components=3,
        max_appearance_components=4,
        verbose=False,
    )


@pytest.mark.parametrize(
    "cls",
    [
        ua.AlternatingRegularisedLandmarkMeanShift,
        ua.ProjectOutRegularisedLandmarkMeanShift,
    ],
)
def test_the_aam_term_variance_is_the_held_out_tempered_variance(model, images, cls):
    fitter = UnifiedAAMCLMFitter(model, algorithm_cls=cls, n_shape=3, n_appearance=2)
    (residual,) = model.appearance_residuals
    (algorithm,) = fitter.algorithms
    expected = residual.tempered_variance(2, n_sampled=len(algorithm.interface.i_mask))
    assert algorithm.appearance_variance == expected
    assert algorithm._inv_sigma2 == pytest.approx(1 / expected)
    # and the fit runs
    gt = images[2].landmarks[GROUP]
    assert np.isfinite(
        fitter.fit_from_shape(images[2], gt, max_iters=5, gt_shape=gt).final_error()
    )


def test_a_given_appearance_variance_is_used(model):
    fitter = UnifiedAAMCLMFitter(model, appearance_variance=0.5)
    assert fitter.algorithms[0]._inv_sigma2 == pytest.approx(2.0)


def test_a_model_without_held_out_residuals_warns_and_uses_the_noise_variance(model):
    from copy import copy

    old = copy(model)
    del old.appearance_residuals  # as a model pickled by an older menpofit
    with pytest.warns(UserWarning, match="held-out residual"):
        fitter = UnifiedAAMCLMFitter(old, n_appearance=2)
    algorithm = fitter.algorithms[0]
    assert algorithm.appearance_variance is None
    assert algorithm._inv_sigma2 == pytest.approx(
        algorithm.appearance_model.inverse_noise_variance()
    )
