import numpy as np
import pytest
from menpo.image import Image, MaskedImage

from menpofit.lk.residual import SSD, FourierSSD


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
    residual.steepest_descent_update(sdi, image, template)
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
        residual.steepest_descent_update(sdi, image, template)
        costs.append(residual.cost_closure())
    assert costs[1] == pytest.approx(costs[0], rel=1e-12)
