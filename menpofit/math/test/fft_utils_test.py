import numpy as np
import pytest

from scipy.signal import correlate, fftconvolve

from menpofit.math.fft_utils import crop, fft2, fft_convolve2d, fft_convolve2d_sum, pad


def test_pad_centres_the_pixels_and_keeps_leading_dimensions():
    # np.lib.pad, which this used to call, was removed in NumPy 2
    x = np.ones((2, 3, 3))
    result = pad(x, (6, 7))
    assert result.shape == (2, 6, 7)
    # rows: (6 - 3) // 2 = 1, plus one more at the top because 3 + 2 < 6; columns: 2 on both sides
    assert result[:, 2:5, 2:5] == pytest.approx(np.ones((2, 3, 3)))
    assert result.sum() == pytest.approx(2 * 9)


def test_pad_symmetric_boundary():
    x = np.arange(9.0).reshape(1, 3, 3)
    result = pad(x, (5, 5), boundary="symmetric")
    assert result.shape == (1, 5, 5)
    assert result[:, 1:4, 1:4] == pytest.approx(x)
    assert result[0, 0, 1:4] == pytest.approx(x[0, 0])  # mirrored first row


@pytest.mark.parametrize("shape", [(8, 9), (9, 8), (7, 7), (10, 11)])
def test_crop_returns_the_centre(shape):
    x = np.random.RandomState(0).rand(2, 11, 12)
    result = crop(x, shape)
    assert result.shape == (2,) + shape
    top = (11 - shape[0]) // 2 + (1 if (11 - shape[0]) % 2 else 0)
    left = (12 - shape[1]) // 2 + (1 if (12 - shape[1]) % 2 else 0)
    assert np.array_equal(result, x[:, top : top + shape[0], left : left + shape[1]])


def test_crop_to_the_same_shape_is_the_identity():
    # a margin of 0 used to give the slice [0:-0], which is empty
    x = np.random.RandomState(1).rand(1, 6, 7)
    assert np.array_equal(crop(x, (6, 7)), x)


@pytest.mark.parametrize("filter_size", [3, 5, 9, 17])
def test_fft_convolution_with_a_centred_delta_filter_is_the_identity(filter_size):
    x = np.random.RandomState(2).rand(2, 12, 13)
    f = np.zeros((2, filter_size, filter_size))
    f[:, filter_size // 2, filter_size // 2] = 1.0
    result = fft_convolve2d(x, f, mode="same")
    assert result.shape == x.shape
    assert result == pytest.approx(x, abs=1e-9)


_SHAPES = [((12, 13), (5, 5)), ((12, 13), (4, 6)), ((11, 10), (3, 7)), ((9, 9), (2, 1))]


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("x_shape, f_shape", _SHAPES)
def test_fft_convolve2d_equals_scipy(mode, x_shape, f_shape):
    # the extended grid used to be x + f // 2 - 1, too small for a linear
    # convolution: the outer ring wrapped around, and 'valid' was x - f // 2 + 1
    rng = np.random.RandomState(3)
    x = rng.randn(2, *x_shape)
    f = rng.randn(2, *f_shape)
    expected = fftconvolve(x, f, mode=mode, axes=(-2, -1))
    result = fft_convolve2d(x, f, mode=mode)
    assert result.shape == expected.shape
    assert result == pytest.approx(expected, abs=1e-10)
    summed = fft_convolve2d_sum(x, f, mode=mode)
    assert summed == pytest.approx(expected.sum(axis=0, keepdims=True), abs=1e-10)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("x_shape, f_shape", _SHAPES)
def test_fft_convolve2d_with_correlation_kernel_equals_scipy_correlate(
    mode, x_shape, f_shape
):
    rng = np.random.RandomState(4)
    x = rng.randn(1, *x_shape)
    f = rng.randn(1, *f_shape)
    expected = correlate(x[0], f[0], mode=mode, method="direct")
    result = fft_convolve2d(x, f[:, ::-1, ::-1], mode=mode)[0]
    assert result == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("x_shape, f_shape", _SHAPES)
def test_fft_convolve2d_with_a_frequency_filter_equals_scipy(mode, x_shape, f_shape):
    # fft_filter=True with 'same' or 'valid' used to raise UnboundLocalError
    rng = np.random.RandomState(5)
    x = rng.randn(2, *x_shape)
    f = rng.randn(2, *f_shape)
    ext_shape = np.asarray(x_shape) + np.asarray(f_shape) - 1
    fft_f = fft2(pad(f, ext_shape))
    expected = fftconvolve(x, f, mode=mode, axes=(-2, -1))
    result = fft_convolve2d(x, fft_f, mode=mode, fft_filter=True, filter_shape=f_shape)
    assert result == pytest.approx(expected, abs=1e-10)
    summed = fft_convolve2d_sum(
        x, fft_f, mode=mode, fft_filter=True, filter_shape=f_shape, axis=0
    )
    assert summed == pytest.approx(expected.sum(axis=0, keepdims=True), abs=1e-10)


@pytest.mark.parametrize("f_size", [3, 5, 6, 7])
def test_fft_convolve2d_same_on_the_smallest_frequency_grid(f_size):
    # 'same' with zero padding only needs a grid of x + f // 2 samples
    rng = np.random.RandomState(6)
    x = rng.randn(1, 11, 12)
    f = rng.randn(1, f_size, f_size)
    ext_shape = np.asarray(x.shape[-2:]) + f_size // 2
    fft_f = fft2(pad(f, ext_shape))
    expected = fftconvolve(x, f, mode="same", axes=(-2, -1))
    result = fft_convolve2d(
        x, fft_f, mode="same", fft_filter=True, filter_shape=(f_size, f_size)
    )
    assert result == pytest.approx(expected, abs=1e-10)
    if f_size % 2:
        # an odd filter's centre is known without its shape
        assert fft_convolve2d(x, fft_f, fft_filter=True) == pytest.approx(
            expected, abs=1e-10
        )


def test_fft_convolve2d_frequency_filter_needs_its_shape_outside_same_mode():
    x = np.ones((1, 5, 5))
    fft_f = fft2(pad(np.ones((1, 3, 3)), (7, 7)))
    with pytest.raises(ValueError):
        fft_convolve2d(x, fft_f, mode="valid", fft_filter=True)
