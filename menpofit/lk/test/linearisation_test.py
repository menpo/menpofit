"""What each Lucas-Kanade algorithm linearises, as the residuals see it."""

import numpy as np
from menpo.image import MaskedImage
from menpo.shape import PointCloud
from menpo.transform import Affine
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter

from menpofit.lk import (
    LinearisedImage,
    LinearisedTemplate,
    LinearisedWarpedImage,
)
from menpofit.transform import DifferentiableAlignmentAffine


def scene():
    rng = np.random.RandomState(0)
    image = MaskedImage(gaussian_filter(rng.randn(80, 90), 2.0)[None])
    template = MaskedImage.init_blank((30, 40))
    source = PointCloud(np.array([[0.0, 0.0], [0.0, 39.0], [29.0, 0.0], [29.0, 39.0]]))
    target = Affine(np.array([[1.1, 0.1, 20.0], [-0.05, 0.95, 25.0], [0, 0, 1]])).apply(
        source
    )
    transform = DifferentiableAlignmentAffine(source, target)
    template = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    return image, template, transform


def jacobian(transform, template):
    dW_dp = np.rollaxis(transform.d_dp(template.indices()), -1)
    return dW_dp.reshape(dW_dp.shape[:1] + template.shape + dW_dp.shape[-1:])


def test_the_inverse_algorithm_linearises_the_template():
    image, template, transform = scene()
    warped = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    linearisation = LinearisedTemplate(template)
    dW_dp = jacobian(transform, template)
    assert linearisation.warped() is template
    frame, J = linearisation.in_template_frame(dW_dp)
    assert frame is template and J is dW_dp
    linearised, reference = linearisation.order(warped, template)
    assert linearised is template and reference is warped


def test_the_forward_compositional_algorithm_linearises_the_warped_image():
    image, template, transform = scene()
    warped = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    linearisation = LinearisedWarpedImage(warped)
    frame, J = linearisation.in_template_frame(jacobian(transform, template))
    assert frame is warped
    linearised, reference = linearisation.order(warped, template)
    assert linearised is warped and reference is template


def test_the_forward_additive_algorithm_linearises_the_image_in_its_frame():
    image, template, transform = scene()
    linearisation = LinearisedImage(image, template, transform)
    warped = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    assert_allclose(linearisation.warped().pixels, warped.pixels)
    # its gradient is the input image's, warped onto the template
    from menpo.feature import gradient

    expected = gradient(image).warp_to_mask(
        template.mask, transform, warp_landmarks=False
    )
    assert_allclose(linearisation.gradient().pixels, expected.pixels)
    # and the parameters move the warped image by (dW/dx)^-1 dW/dp in the template frame
    dW_dp = jacobian(transform, template)
    _, dx_dp = linearisation.in_template_frame(dW_dp)
    A = transform.h_matrix[:2, :2]
    expected = np.einsum("jk,k...p->j...p", np.linalg.inv(A), dW_dp)
    assert_allclose(dx_dp, expected, atol=1e-12)
    assert linearisation.order(warped, template) == (warped, template)


def test_the_template_features_are_computed_once():
    # the template does not change between the inverse algorithm's iterations
    image, template, transform = scene()
    warped = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    calls = []

    def compute(im):
        calls.append(im)
        return im.as_vector() * 2

    linearisation = LinearisedTemplate(template)
    first = linearisation.features(template, compute)
    assert linearisation.features(template, compute) is first
    linearisation.features(warped, compute)
    linearisation.features(warped, compute)
    assert [c is template for c in calls] == [True, False, False]
    # the other linearisations compute every time
    other = LinearisedWarpedImage(warped)
    other.features(template, compute)
    other.features(template, compute)
    assert len(calls) == 5


class UncachedTemplate(LinearisedTemplate):
    # the template linearised without keeping its features
    def features(self, image, compute):
        return compute(image)


def test_an_inverse_fit_with_the_cache_takes_the_same_steps():
    from menpofit.lk import GradientCorrelation, GradientImages, InverseCompositional

    image, template, transform = scene()
    start = Affine(np.array([[1.0, 0.02, 1.5], [-0.01, 1.0, -1.0], [0, 0, 1]])).apply(
        transform.target
    )
    for residual in (GradientImages, GradientCorrelation):
        runs = []
        for cache in (True, False):
            t = DifferentiableAlignmentAffine(transform.source, transform.source)
            algorithm = InverseCompositional(template, t, residual())
            if not cache:
                algorithm._linearisation = UncachedTemplate(template)
            runs.append(
                np.array(
                    algorithm.run(image, start, max_iters=5).homogeneous_parameters
                )
            )
        assert_allclose(runs[0], runs[1], rtol=0, atol=1e-12)
