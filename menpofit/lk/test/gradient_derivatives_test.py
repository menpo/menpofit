import numpy as np
import pytest
from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud
from menpo.transform import Affine
from scipy.ndimage import gaussian_filter

from menpofit.lk.linearisation import LinearisedTemplate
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


def _gradient_vectors(image):
    # central-difference gradient (y, x) with the one-pixel boundary set to zero
    g = np.stack(np.gradient(image.pixels[0]))
    g[:, [0, -1], :] = 0
    g[:, :, [0, -1]] = 0
    return g


def _finite_difference_jacobian(template, transform, features, h=1e-3):
    # derivative of the features of the template warped by p (cubic
    # interpolation) at the identity
    p0 = transform.as_vector()
    columns = []
    for j in range(p0.size):
        e = np.zeros_like(p0)
        e[j] = h
        warped = [
            template.warp_to_mask(
                template.mask,
                transform.from_vector(p0 + sign * e),
                warp_landmarks=False,
                order=3,
            )
            for sign in (1, -1)
        ]
        columns.append((features(warped[0]) - features(warped[1])) / (2 * h))
    return np.stack(columns, axis=-1)


@pytest.mark.parametrize("residual_cls", [GradientImages, GradientCorrelation])
def test_gradient_residual_steepest_descent_images_match_finite_differences(
    residual_cls,
):
    # the derivatives of the features used to be "symmetrised" (d_x f_y set to
    # d_y f_x), which holds for a gradient but not for the normalised gradient
    # or the unit orientation field: relative error 0.23 (GI) and 0.35 (GC)
    _, template, source, _ = _scene()
    transform = DifferentiableAlignmentAffine(source, source)
    dW_dp = np.rollaxis(transform.d_dp(template.indices()), -1)
    dW_dp = dW_dp.reshape(dW_dp.shape[:1] + template.shape + dW_dp.shape[-1:])
    residual = residual_cls()
    sdi, _ = residual.steepest_descent_images(LinearisedTemplate(template), dW_dp)
    g = _gradient_vectors(template)
    norm = np.sqrt((g**2).sum(axis=0))
    if residual_cls is GradientImages:
        median = np.median(norm)  # the regularisation is a constant of the fit

        def features(image):
            gi = _gradient_vectors(image)
            return gi / (np.sqrt((gi**2).sum(axis=0)) + median)

        # interior pixels
        mask = np.zeros(template.shape, dtype=bool)
        mask[5:-5, 5:-5] = True
        tolerance = 0.18
    else:
        phi = np.arctan2(g[0], g[1])

        def features(image):
            gi = _gradient_vectors(image)
            return np.sin(np.arctan2(gi[0], gi[1]) - phi)

        # interior pixels with a well-defined orientation
        mask = np.zeros(template.shape, dtype=bool)
        mask[5:-5, 5:-5] = True
        mask &= norm > np.median(norm)
        tolerance = 0.2
    expected = _finite_difference_jacobian(template, transform, features)
    sdi = sdi.reshape(expected.shape)
    error = np.linalg.norm((sdi - expected)[..., mask, :])
    assert error / np.linalg.norm(expected[..., mask, :]) < tolerance
