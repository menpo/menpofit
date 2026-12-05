"""The perturbed similarities used to initialise fitting and to train the cascaded regressors."""

import numpy as np
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpofit.fitter import noisy_alignment_similarity_transform


def shapes() -> tuple[PointCloud, PointCloud]:
    rng = np.random.RandomState(0)
    source = PointCloud(
        rng.randn(20, 2) * 10
    )  # a reference frame shape near the origin
    target = PointCloud(
        source.points * 3 + np.array([400.0, 300.0])
    )  # the same shape in an image
    return source, target


def scales_and_centres(noise_percentage, n=2000):
    source, target = shapes()
    np.random.seed(1)
    out = []
    for _ in range(n):
        transform = noisy_alignment_similarity_transform(
            source, target, noise_type="uniform", noise_percentage=noise_percentage
        )
        scale = np.linalg.norm(transform.h_matrix[:2, 0]) / 3
        out.append((scale, *(transform.apply(source).centre() - target.centre())))
    return np.array(out), target


def test_uniform_scale_noise_is_uniform_in_its_range():
    out, _ = scales_and_centres([0.05, 0, 0])
    scale = out[:, 0] - 1
    # 1 + U(-0.025, 0.025): bounded, centred, with the variance of a uniform distribution
    assert scale.min() >= -0.025 and scale.max() <= 0.025
    assert abs(scale.mean()) < 0.002
    assert_allclose(scale.std(), 0.05 / np.sqrt(12), rtol=0.05)
