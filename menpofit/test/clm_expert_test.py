import numpy as np
import pytest
from menpo.image import Image
from menpo.shape import PointCloud
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve

from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble
from menpofit.math.fft_utils import crop, ifft2


def _textured_images(n, seed=0):
    rng = np.random.RandomState(seed)
    images, shapes = [], []
    for _ in range(n):
        images.append(Image(gaussian_filter(rng.randn(40, 40), 1.5)[None]))
        centre = 20.0 + rng.randint(-3, 4, size=(2, 2))
        shapes.append(PointCloud(centre.astype(float)))
    return images, shapes


def _ensemble(images, shapes):
    return CorrelationFilterExpertEnsemble(
        images, shapes, patch_shape=(7, 7), context_shape=(14, 14)
    )


def test_incremented_ensemble_equals_the_ensemble_trained_at_once():
    images, shapes = _textured_images(12)
    batch = _ensemble(images, shapes)
    incremented = _ensemble(images[:9], shapes[:9])
    incremented.increment(images[9:], shapes[9:])
    assert incremented.n_images == batch.n_images == 12
    scale = np.abs(batch.fft_padded_filters).max()
    assert np.allclose(
        incremented.fft_padded_filters,
        batch.fft_padded_filters,
        rtol=0,
        atol=1e-12 * scale,
    )


@pytest.mark.parametrize("patch_shape", [(7, 7), (8, 6)])
def test_expert_response_is_the_linear_convolution_of_patch_and_filter(patch_shape):
    images, shapes = _textured_images(6)
    ensemble = CorrelationFilterExpertEnsemble(
        images, shapes, patch_shape=patch_shape, context_shape=(14, 14)
    )
    image, shape = images[0], shapes[0]
    response = ensemble.predict_response(image, shape)
    patches = ensemble._extract_patches(image, shape)
    for patch, fft_padded_filter, r in zip(
        patches, ensemble.fft_padded_filters, response
    ):
        spatial_filter = crop(np.real(ifft2(fft_padded_filter)), patch_shape)
        expected = sum(
            convolve(x, f, mode="same") for x, f in zip(patch, spatial_filter)
        )
        # the whole map, outer ring included, is the linear (not circular) convolution
        assert np.allclose(r[0], expected, rtol=0, atol=1e-12 * np.abs(expected).max())
