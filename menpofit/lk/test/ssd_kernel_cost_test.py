import numpy as np
import pytest
from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud

from menpofit.lk.algorithm import InverseCompositional
from menpofit.lk.residual import SSD, FourierSSD
from menpofit.transform import DifferentiableAlignmentAffine


def _first_cost(residual, shape, seed=0, margin=2):
    # one inverse compositional iteration with the template's grid placed
    # `margin` pixels inside a larger image: every sample lands on an interior
    # pixel, so the warped image is that image patch whatever the rounding of
    # the alignment (a sample a hair past the last row or column of the image
    # is outside it and reads zero), and the cost is that of patch - template
    rng = np.random.RandomState(seed)
    image = Image(rng.randn(2, shape[0] + 2 * margin, shape[1] + 2 * margin))
    template = MaskedImage(rng.randn(2, *shape))
    corners = PointCloud(
        np.array(
            [
                [0, 0],
                [0, shape[1] - 1],
                [shape[0] - 1, 0],
                [shape[0] - 1, shape[1] - 1],
            ],
            dtype=float,
        )
    )
    transform = DifferentiableAlignmentAffine(corners, corners)
    result = InverseCompositional(template, transform, residual).run(
        image, PointCloud(corners.points + margin), max_iters=1, return_costs=True
    )
    patch = image.pixels[:, margin : margin + shape[0], margin : margin + shape[1]]
    assert result.costs is not None
    return result.costs[0], patch - template.pixels


@pytest.mark.parametrize("residual_cls", [SSD, FourierSSD])
@pytest.mark.parametrize("shape", [(12, 9), (10, 10)])
def test_kernel_cost_is_the_filtered_sum_of_squares(residual_cls, shape):
    # the Fourier-domain kernel used to be broadcast as k[..., None] against the
    # (ch, h, w) error: a ValueError for non-square images, a wrong (h, w, w)
    # product for square ones
    kernel = np.random.RandomState(1).rand(*shape)
    cost, error = _first_cost(residual_cls(kernel=kernel), shape)
    # Parseval: x^T ifft(k fft(x)) = sum(k |fft(x)|^2) / (h w), per channel
    expected = (kernel * np.abs(np.fft.fft2(error)) ** 2).sum() / np.prod(shape)
    assert cost == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("residual_cls", [SSD, FourierSSD])
def test_unit_kernel_cost_equals_the_plain_cost(residual_cls):
    shape = (12, 9)
    plain, error = _first_cost(residual_cls(), shape, seed=2)
    filtered, _ = _first_cost(residual_cls(kernel=np.ones(shape)), shape, seed=2)
    assert plain == pytest.approx((error**2).sum(), rel=1e-10)
    assert filtered == pytest.approx(plain, rel=1e-10)
