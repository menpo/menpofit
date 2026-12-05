import numpy as np
import pytest
from numpy.fft import fft2, ifft2

from menpofit.math.correlationfilter import mccf, mosse
from menpofit.math.fft_utils import pad


def _mosse_lags(X, y, l):
    # every lag of the MOSSE filter, lag zero at index 0
    ext = (X.shape[-2] + y.shape[-2] - 1, X.shape[-1] + y.shape[-1] - 1)
    Xh = fft2(pad(X, ext))
    yh = fft2(pad(y, ext))
    F = (Xh.conj() * yh).sum(axis=0) / ((Xh.conj() * Xh).sum(axis=0) + l)
    return np.real(ifft2(F))


@pytest.mark.parametrize(
    "patch, response",
    [((12, 10), (7, 5)), ((12, 11), (7, 5)), ((12, 10), (8, 6)), ((11, 11), (8, 6))],
)
@pytest.mark.parametrize("cf", [mosse, mccf])
def test_filter_has_lag_zero_where_a_same_convolution_puts_it(cf, patch, response):
    # scipy.signal.convolve(x, f, mode='same'), like the CLM experts, takes lag
    # zero of an s-wide filter at index (s - 1) // 2, whatever the parities
    rng = np.random.RandomState(0)
    X = rng.randn(5, 1, *patch)
    y = rng.rand(1, *response)
    f, _, _ = cf(X, y, l=0.1)
    lags = _mosse_lags(X, y, 0.1)
    centre = ((response[0] - 1) // 2, (response[1] - 1) // 2)
    expected = np.roll(lags, centre, axis=(-2, -1))[..., : response[0], : response[1]]
    assert np.allclose(f, expected, rtol=0, atol=1e-12)
