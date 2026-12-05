"""The perturbed similarities used to initialise fitting and to train the cascaded regressors."""

import numpy as np
import pytest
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


def test_rotation_and_scale_noise_keep_the_shape_centred_on_the_target():
    out, _ = scales_and_centres([0.05, 0.05, 0], n=50)
    assert_allclose(out[:, 1:], 0, atol=1e-8)


@pytest.mark.parametrize("noise_type", ["uniform", "gaussian"])
def test_translation_noise_is_in_the_target_frame(noise_type):
    source, target = shapes()
    np.random.seed(2)
    offsets = np.array(
        [
            noisy_alignment_similarity_transform(
                source, target, noise_type=noise_type, noise_percentage=[0, 0, 0.05]
            )
            .apply(source)
            .centre()
            - target.centre()
            for _ in range(500)
        ]
    )
    # at most 5% of the target's range (uniform), or 3 standard deviations of 5%/3 (gaussian, almost surely)
    assert np.all(
        np.abs(offsets)
        <= 0.05 * target.range() * (1 + 1e-9 if noise_type == "uniform" else 1.5)
    )
    if noise_type == "uniform":
        assert_allclose(
            offsets.std(axis=0), 0.05 * target.range() / np.sqrt(3), rtol=0.1
        )
