import numpy as np
import pytest
from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud
from menpo.transform import Affine
from scipy.ndimage import gaussian_filter

from menpofit.lk.algorithm import (
    ForwardAdditive,
    ForwardCompositional,
    InverseCompositional,
)
from menpofit.lk.residual import GradientCorrelation, GradientImages
from menpofit.transform import DifferentiableAlignmentAffine


def _scene(size=40, seed=0, scale=1.0, angle=0.2):
    # a smooth random image, a template cut out of it by a known affine warp and
    # the template's corners as the shape that drives the warp
    rng = np.random.RandomState(seed)
    image = Image(gaussian_filter(rng.randn(110, 110), 4.0)[None] * 10)
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    warp = Affine(np.array([[c, -s, 30.0], [s, c, 25.0], [0, 0, 1]]))
    template = image.warp_to_mask(
        MaskedImage.init_blank((size, size)).mask, warp, warp_landmarks=False
    )
    source = PointCloud(
        np.array([[0, 0], [0, size - 1], [size - 1, 0], [size - 1, size - 1.0]])
    )
    return image, template, source, warp.apply(source)


def _fit(algorithm_cls, residual, n_iters, seed=0, magnitude=1.5):
    image, template, source, ground_truth = _scene()
    rng = np.random.RandomState(seed)
    initial = PointCloud(ground_truth.points + rng.randn(4, 2) * magnitude)
    transform = DifferentiableAlignmentAffine(source, source)
    algorithm = algorithm_cls(template, transform, residual)
    algorithm.run(image, initial, max_iters=n_iters)
    final = transform.apply(source.points)
    return np.sqrt(((final - ground_truth.points) ** 2).sum(axis=1)).mean()


def _gradient_vectors(image):
    # central-difference gradient (y, x) with the one-pixel boundary set to zero
    g = np.stack(np.gradient(image.pixels[0]))
    g[:, [0, -1], :] = 0
    g[:, :, [0, -1]] = 0
    return g


def _expected_error(residual_cls, image, template):
    gi, gt = _gradient_vectors(image), _gradient_vectors(template)
    if residual_cls is GradientImages:

        def regularise(g):
            norm = np.sqrt((g**2).sum(axis=0))
            return g / (norm + np.median(norm))

        return (regularise(gi) - regularise(gt)).ravel()
    phi_i = np.arctan2(gi[0], gi[1])
    phi_t = np.arctan2(gt[0], gt[1])
    return np.sin(phi_i - phi_t).ravel()


@pytest.mark.parametrize("residual_cls", [GradientImages, GradientCorrelation])
def test_gradient_residual_error_compares_the_image_with_the_template(residual_cls):
    # forward compositional gives the steepest descent images of the warped
    # image: its features used to be stored as the "template" features, so the
    # error compared it with itself and was identically zero
    image, template, source, ground_truth = _scene()
    initial = PointCloud(ground_truth.points + 1.0)
    transform = DifferentiableAlignmentAffine(source, source)
    residual = residual_cls()
    ForwardCompositional(template, transform, residual).run(image, initial, max_iters=1)
    transform.set_target(initial)
    IWxp = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    expected = _expected_error(residual_cls, IWxp, template)
    assert np.abs(expected).max() > 0.1
    assert residual._error_img == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "algorithm_cls", [ForwardAdditive, ForwardCompositional, InverseCompositional]
)
@pytest.mark.parametrize("residual_cls", [GradientImages, GradientCorrelation])
def test_gradient_residuals_recover_a_known_affine_warp(algorithm_cls, residual_cls):
    # forward compositional used to stop after one iteration without moving and
    # forward additive ignored the template and drifted away
    assert _fit(algorithm_cls, residual_cls(), n_iters=10) < 0.05


@pytest.mark.parametrize("residual_cls", [GradientImages, GradientCorrelation])
def test_gradient_residuals_forward_additive_steps_match_forward_compositional(
    residual_cls,
):
    # for an affine warp a change dp of the forward additive parameters moves the
    # warped image by (dW/dx)^-1 dW/dp dp in the template frame, so FA must take
    # the same steps as FC. FA used to differentiate the warped image gradient in
    # template coordinates and multiply it by dW/dp, missing (dW/dx)^-1
    image, template, source, ground_truth = _scene(scale=1.3, angle=0.5)
    initial = PointCloud(ground_truth.points + np.random.RandomState(0).randn(4, 2))
    shapes = []
    for algorithm_cls in [ForwardAdditive, ForwardCompositional]:
        transform = DifferentiableAlignmentAffine(source, source)
        algorithm = algorithm_cls(template, transform, residual_cls())
        algorithm.run(image, initial, max_iters=3)
        shapes.append(transform.apply(source.points))
    assert shapes[0] == pytest.approx(shapes[1], abs=1e-8)
