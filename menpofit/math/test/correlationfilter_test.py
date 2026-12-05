import numpy as np
import pytest
from numpy.fft import fft2, ifft2

from menpofit.math.correlationfilter import imccf, imosse, mccf, mosse
from menpofit.math.fft_utils import pad


def _training_set(n=5, k=3, patch=(12, 11), response=(7, 6), seed=0):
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
    # lag zero at index (ext - 1) // 2, the centre of a 'same' convolution
    centre = ((ext[0] - 1) // 2, (ext[1] - 1) // 2)
    return np.roll(np.real(ifft2(f)), centre, axis=(-2, -1))


def test_mccf_matches_the_per_frequency_closed_form():
    X, y = _training_set()
    f, sXY, sXX = mccf(X, y, l=0.1, crop_filter=False)
    assert np.allclose(f, _mccf_closed_form(X, y, 0.1), rtol=0, atol=1e-12)
    # the energies are dense per-frequency blocks: (k, H, W) and (k, k, H, W)
    assert sXY.shape == (3, 18, 16)
    assert sXX.shape == (3, 3, 18, 16)
    # each frequency's auto spectral energy is Hermitian
    assert np.allclose(sXX, np.conj(np.swapaxes(sXX, 0, 1)))


def test_mosse_equals_single_channel_mccf():
    X, y = _training_set(k=1)
    f_mosse, sXY_mosse, sXX_mosse = mosse(X, y, l=0.1)
    f_mccf, sXY_mccf, sXX_mccf = mccf(X, y, l=0.1)
    assert np.allclose(f_mosse, f_mccf, rtol=0, atol=1e-12)
    assert np.allclose(sXY_mosse, sXY_mccf)
    assert np.allclose(sXX_mosse, sXX_mccf[0])


@pytest.mark.parametrize(
    "cf, icf, k", [(mosse, imosse, 2), (mccf, imccf, 1), (mccf, imccf, 3)]
)
def test_incremental_training_equals_batch_training(cf, icf, k):
    X, y = _training_set(n=7, k=k)
    f_batch, sXY_batch, sXX_batch = cf(X, y, l=0.1)
    _, sXY_old, sXX_old = cf(X[:4], y, l=0.1)
    f_incr, sXY_incr, sXX_incr = icf(sXY_old, sXX_old, X[4:], y, l=0.1)
    assert np.allclose(sXY_incr, sXY_batch, rtol=1e-12, atol=0)
    assert np.allclose(sXX_incr, sXX_batch, rtol=1e-12, atol=0)
    assert np.allclose(f_incr, f_batch, rtol=0, atol=1e-12 * np.abs(f_batch).max())


@pytest.mark.parametrize("cf, icf", [(mosse, imosse), (mccf, imccf)])
def test_forgetting_factor_discounts_the_old_energies(cf, icf):
    X, y = _training_set(n=7, k=1)
    _, sXY_old, sXX_old = cf(X[:4], y, l=0.1)
    _, sXY_new, sXX_new = cf(X[4:], y, l=0.1)
    _, sXY, sXX = icf(sXY_old, sXX_old, X[4:], y, l=0.1, f=0.25)
    assert np.allclose(sXY, 0.25 * sXY_old + sXY_new)
    assert np.allclose(sXX, 0.25 * sXX_old + sXX_new)
    # forgetting everything leaves the filter of the new images alone
    f_forget, _, _ = icf(sXY_old, sXX_old, X[4:], y, l=0.1, f=0.0)
    f_new, _, _ = cf(X[4:], y, l=0.1)
    assert np.allclose(f_forget, f_new, rtol=0, atol=1e-12)
