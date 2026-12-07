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
