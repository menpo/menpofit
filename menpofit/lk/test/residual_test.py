import numpy as np
import pytest
from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud
from menpo.transform import Affine
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from menpofit.lk.algorithm import (
    ForwardAdditive,
    ForwardCompositional,
    InverseCompositional,
)
from menpofit.lk.residual import (
    ECC,
    SSD,
    FourierSSD,
    GradientCorrelation,
    GradientImages,
)
from menpofit.transform import DifferentiableAlignmentAffine


def _random_images(shape, n_channels=2, seed=0):
    rng = np.random.RandomState(seed)
    image = Image(rng.randn(n_channels, *shape))
    template = MaskedImage(rng.randn(n_channels, *shape))
    return image, template


@pytest.mark.parametrize("residual_cls", [SSD, FourierSSD])
@pytest.mark.parametrize("shape", [(12, 9), (10, 10)])
def test_kernel_cost_is_the_filtered_sum_of_squares(residual_cls, shape):
    # the Fourier-domain kernel used to be broadcast as k[..., None] against the
    # (ch, h, w) error: a ValueError for non-square images, a wrong (h, w, w)
    # product for square ones
    rng = np.random.RandomState(1)
    kernel = rng.rand(*shape)
    image, template = _random_images(shape)
    residual = residual_cls(kernel=kernel)
    sdi = np.zeros((image.pixels.size, 1))
    residual.steepest_descent_update(sdi, image, template, inverse=True)
    error = image.pixels - template.pixels
    # Parseval: x^T ifft(k fft(x)) = sum(k |fft(x)|^2) / (h w), per channel
    expected = (kernel * np.abs(np.fft.fft2(error)) ** 2).sum() / np.prod(shape)
    assert residual.cost_closure() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("residual_cls", [SSD, FourierSSD])
def test_unit_kernel_cost_equals_the_plain_cost(residual_cls):
    shape = (12, 9)
    image, template = _random_images(shape, seed=2)
    sdi = np.zeros((image.pixels.size, 1))
    costs = []
    for kernel in [None, np.ones(shape)]:
        residual = residual_cls(kernel=kernel)
        residual.steepest_descent_update(sdi, image, template, inverse=True)
        costs.append(residual.cost_closure())
    assert costs[1] == pytest.approx(costs[0], rel=1e-12)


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


@pytest.mark.parametrize("inverse", [False, True])
def test_ecc_step_maximises_the_linearised_correlation(inverse):
    # forward algorithms linearise the image w: maximise t^T (w + G dp) / |w + G dp|
    # with dp = -H^-1 sdu; the inverse one linearises the template t: maximise
    # w^T (t + G dp) / |t + G dp| with dp = H^-1 sdu. The forward step used the
    # inverse form l w - t, and the inverse step the forward lambda
    rng = np.random.RandomState(0)
    n_pixels, n_params = 300, 4
    template = Image(rng.randn(1, 15, 20))
    image = Image(template.pixels + 0.3 * rng.randn(1, 15, 20))
    G = 0.05 * rng.randn(n_pixels, n_params)
    ecc = ECC()
    H = ecc.hessian(G)
    sdu = ecc.steepest_descent_update(G, image, template, inverse=inverse)
    w = ecc._normalise_images(image).as_vector()
    t = ecc._normalise_images(template).as_vector()
    linearised, other = (t, w) if inverse else (w, t)
    dp = np.linalg.solve(H, sdu) * (1 if inverse else -1)

    def rho(d):
        v = linearised + G.dot(d)
        return other.dot(v) / np.linalg.norm(v)

    best = minimize(lambda d: -rho(d), np.zeros(n_params), tol=1e-12).x
    # the paper's step is the exact maximiser in both directions; the inverse
    # step used the forward lambda (lin = w), off by ~1% in dp
    assert rho(dp) == pytest.approx(rho(best), abs=1e-12)
    best = minimize(lambda d: -rho(d), dp, method="BFGS", options={"gtol": 1e-14}).x
    assert dp == pytest.approx(best, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(
    "algorithm_cls, n_iters",
    [(ForwardAdditive, 5), (ForwardCompositional, 5), (InverseCompositional, 15)],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_ecc_recovers_a_known_affine_warp(algorithm_cls, n_iters, seed):
    # forward additive used to diverge (its steepest descent images were scaled
    # by the norm of the whole image, the error by that of the warped region)
    # and forward compositional was still 0.02-0.24 px off after 5 iterations
    # with the inverse-form step
    assert _fit(algorithm_cls, ECC(), n_iters, seed=seed, magnitude=3.0) < 5e-3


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
    # error compared the image with itself and was identically zero
    image, template, source, ground_truth = _scene()
    transform = DifferentiableAlignmentAffine(source, ground_truth)
    transform.set_target(PointCloud(ground_truth.points + 1.0))
    IWxp = image.warp_to_mask(template.mask, transform, warp_landmarks=False)
    dW_dp = np.rollaxis(transform.d_dp(template.indices()), -1)
    dW_dp = dW_dp.reshape(dW_dp.shape[:1] + template.shape + dW_dp.shape[-1:])
    residual = residual_cls()
    sdi, _ = residual.steepest_descent_images(IWxp, dW_dp)
    residual.steepest_descent_update(sdi, IWxp, template, inverse=False)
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
    sdi, _ = residual.steepest_descent_images(template, dW_dp)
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
