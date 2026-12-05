import numpy as np
from numpy.fft import fft2, ifft2

from menpofit.math.correlationfilter import mccf, mosse
from menpofit.math.fft_utils import pad


def _training_set(n=5, k=3, patch=(12, 10), response=(7, 5), seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, k, *patch)
    y = rng.rand(1, *response)
    return X, y


def _mccf_closed_form(X, y, l):
    # Kiani Galoogahi et al. 2013: at every frequency solve
    # (sum_n conj(x_n) x_n^T + l I) f = sum_n conj(x_n) y, one k x k system each
    ext = (X.shape[-2] + y.shape[-2] - 1, X.shape[-1] + y.shape[-1] - 1)
    Xh = fft2(pad(X, ext))
    yh = fft2(pad(y, ext))[0]
    k = X.shape[1]
    f = np.empty((k,) + ext, dtype=complex)
    for u in range(ext[0]):
        for v in range(ext[1]):
            x = Xh[:, :, u, v]
            A = x.conj().T @ x + l * np.eye(k)
            f[:, u, v] = np.linalg.solve(A, x.conj().sum(axis=0) * yh[u, v])
    # the filter of the (odd) response shape, lag zero at its centre
    h, w = y.shape[-2:]
    filt = np.roll(np.real(ifft2(f)), (h // 2, w // 2), axis=(-2, -1))
    return filt[..., :h, :w]


def test_mccf_matches_the_per_frequency_closed_form():
    X, y = _training_set()
    f, sXY, sXX = mccf(X, y, l=0.1)
    assert np.allclose(f, _mccf_closed_form(X, y, 0.1), rtol=0, atol=1e-12)
    # the energies are dense per-frequency blocks: (k, H, W) and (k, k, H, W)
    assert sXY.shape == (3, 18, 14)
    assert sXX.shape == (3, 3, 18, 14)
    # each frequency's auto spectral energy is Hermitian
    assert np.allclose(sXX, np.conj(np.swapaxes(sXX, 0, 1)))


def test_mosse_equals_single_channel_mccf():
    X, y = _training_set(k=1)
    f_mosse, sXY_mosse, sXX_mosse = mosse(X, y, l=0.1)
    f_mccf, sXY_mccf, sXX_mccf = mccf(X, y, l=0.1)
    assert np.allclose(f_mosse, f_mccf, rtol=0, atol=1e-12)
    assert np.allclose(sXY_mosse, sXY_mccf)
    assert np.allclose(sXX_mosse, sXX_mccf[0])
