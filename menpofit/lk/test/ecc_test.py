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
from menpofit.lk.linearisation import LinearisedTemplate, LinearisedWarpedImage
from menpofit.lk.residual import ECC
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


@pytest.mark.parametrize("inverse", [False, True])
def test_ecc_step_maximises_the_linearised_correlation(inverse):
    # forward algorithms linearise the image w: maximise t^T (w + G dp) / |w + G dp|;
    # the inverse one linearises the template t: maximise w^T (t + G dp) / |t + G dp|.
    # The forward step used the inverse form l w - t, and the inverse step the
    # forward lambda
    rng = np.random.RandomState(0)
    n_pixels, n_params = 300, 4
    template = Image(rng.randn(1, 15, 20))
    image = Image(template.pixels + 0.3 * rng.randn(1, 15, 20))
    G = 0.05 * rng.randn(n_pixels, n_params)
    ecc = ECC()
    H = ecc.hessian(G)
    linearisation = (
        LinearisedTemplate(template) if inverse else LinearisedWarpedImage(image)
    )
    sdu = ecc.steepest_descent_update(G, linearisation, image, template)
    w = ecc._normalise_images(image).as_vector()
    t = ecc._normalise_images(template).as_vector()
    linearised, other = (t, w) if inverse else (w, t)
    # every algorithm steps by dp = -H^-1 sdu
    dp = -np.linalg.solve(H, sdu)

    def rho(d):
        v = linearised + G.dot(d)
        return other.dot(v) / np.linalg.norm(v)

    best = minimize(lambda d: -rho(d), np.zeros(n_params), tol=1e-12).x
    # the paper's step is the exact maximiser in both directions; the inverse
    # step used the forward lambda (lin = w), off by ~1% in dp
    assert rho(dp) == pytest.approx(rho(best), abs=1e-12)
    # rho is flat at its maximum, so a numerical argmax is only accurate to
    # about sqrt(machine epsilon) of dp (1e-6 relative, platform-dependent);
    # 1e-4 still tells the 0.2-1.3% error of the forward lambda apart
    best = minimize(lambda d: -rho(d), dp, method="BFGS", options={"gtol": 1e-14}).x
    assert dp == pytest.approx(best, rel=1e-4)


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
