"""A Lucas-Kanade fit's costs are those of its shapes, the last one included."""

import numpy as np
import pytest
from menpo.shape import PointCloud

from menpofit.lk import (
    ECC,
    SSD,
    FourierSSD,
    GradientCorrelation,
    GradientImages,
    LucasKanadeFitter,
)
from menpofit.lk.algorithm import (
    ForwardAdditive,
    ForwardCompositional,
    InverseCompositional,
)
from menpofit.lk.test.gradient_residuals_test import _scene
from menpofit.transform import DifferentiableAlignmentAffine


def _fitter(residual, algorithm, scales):
    image, template, source, gt = _scene(size=40)
    template.landmarks["PTS"] = source
    fitter = LucasKanadeFitter(
        template,
        group="PTS",
        residual_cls=residual,
        algorithm_cls=algorithm,
        transform=DifferentiableAlignmentAffine,
        scales=scales,
        diagonal=None,
    )
    start = PointCloud(gt.points + np.random.RandomState(0).randn(4, 2) * 1.5)
    return fitter, image, start


@pytest.mark.parametrize(
    "residual", [SSD, FourierSSD, ECC, GradientImages, GradientCorrelation]
)
@pytest.mark.parametrize(
    "algorithm", [ForwardAdditive, ForwardCompositional, InverseCompositional]
)
def test_there_is_a_cost_for_every_shape_after_the_initial_one(residual, algorithm):
    fitter, image, start = _fitter(residual, algorithm, (0.5, 1.0))
    result = fitter.fit_from_shape(image, start, max_iters=[3, 4], return_costs=True)
    # the initial shape, then each scale's starting shape and its iterations: a cost for each but the first
    assert len(result.costs) == len(result.shapes) - 1 == 2 + 3 + 4


@pytest.mark.parametrize(
    "residual", [SSD, FourierSSD, ECC, GradientImages, GradientCorrelation]
)
@pytest.mark.parametrize(
    "algorithm", [ForwardAdditive, ForwardCompositional, InverseCompositional]
)
def test_the_last_cost_is_the_one_the_next_iteration_would_start_from(
    residual, algorithm
):
    fitter, image, start = _fitter(residual, algorithm, (1.0,))
    short = fitter.fit_from_shape(image, start, max_iters=3, return_costs=True)
    longer = fitter.fit_from_shape(image, start, max_iters=4, return_costs=True)
    np.testing.assert_allclose(short.costs, longer.costs[:4], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize(
    "residual", [SSD, FourierSSD, ECC, GradientImages, GradientCorrelation]
)
def test_every_cost_falls_as_a_fit_converges(residual):
    # the correlation residuals report one less the correlation, so every cost is 0 for a perfect match
    fitter, image, start = _fitter(residual, InverseCompositional, (1.0,))
    costs = np.real(
        fitter.fit_from_shape(image, start, max_iters=8, return_costs=True).costs
    )
    assert costs[-1] < 0.05 * costs[0]
    assert np.all(costs >= -1e-12)


def test_the_correlation_costs_are_one_less_the_correlations():
    from menpofit.lk import LinearisedWarpedImage

    image, template, source, gt = _scene(size=40)
    rng = np.random.RandomState(1)
    other = template.copy()
    other.pixels = other.pixels + rng.randn(*other.pixels.shape) * 0.3
    linearisation = LinearisedWarpedImage(other)
    # ECC: half the squared distance of the zero-mean, unit-norm images
    w, t = other.as_vector(), template.as_vector()
    w, t = w - w.mean(), t - t.mean()
    w, t = w / np.linalg.norm(w), t / np.linalg.norm(t)
    assert ECC().cost(linearisation, other, template) == pytest.approx(
        0.5 * np.sum((w - t) ** 2), rel=1e-10
    )
    assert ECC().cost(
        LinearisedWarpedImage(template), template, template
    ) == pytest.approx(0, abs=1e-12)
    # GradientCorrelation: the mean of 1 - cos of the orientation differences
    residual = GradientCorrelation()
    cost = residual.cost(linearisation, other, template)
    cos_a, sin_a = residual._orientations(other)
    cos_b, sin_b = residual._orientations(template)
    assert cost == pytest.approx(
        np.mean(1 - (cos_a * cos_b + sin_a * sin_b)), rel=1e-10
    )
    assert residual.cost(
        LinearisedWarpedImage(template), template, template
    ) == pytest.approx(0, abs=1e-12)
