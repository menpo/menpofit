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
from menpofit.lk.residual import ECC, SSD, FourierSSD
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


def _scene(size=40, seed=0):
    # a smooth random image, a template cut out of it by a known affine warp and
    # the template's corners as the shape that drives the warp
    rng = np.random.RandomState(seed)
    image = Image(gaussian_filter(rng.randn(110, 110), 4.0)[None] * 10)
    c, s = np.cos(0.2), np.sin(0.2)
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
    # inverse form l w - t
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
    assert rho(dp) > rho(np.zeros(n_params))
    if not inverse:
        # the paper's forward step is the exact maximiser
        assert rho(dp) == pytest.approx(rho(best), abs=1e-12)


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
