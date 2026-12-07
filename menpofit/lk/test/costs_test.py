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
    np.testing.assert_allclose(short.costs, longer.costs[:4], rtol=1e-10)
