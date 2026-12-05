import numpy as np
import pytest
from scipy.sparse import issparse

from menpofit.math.correlationfilter import imccf, imosse, mccf, mosse


def _training_set(n=7, k=3, patch=(12, 10), response=(7, 5), seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, k, *patch)
    y = rng.rand(1, *response)
    return X, y


def _dense(energy):
    return energy.toarray() if issparse(energy) else np.asarray(energy)


@pytest.mark.parametrize(
    "cf, icf, k", [(mosse, imosse, 2), (mccf, imccf, 1), (mccf, imccf, 3)]
)
def test_incremental_training_equals_batch_training(cf, icf, k):
    X, y = _training_set(k=k)
    f_batch, sXY_batch, sXX_batch = cf(X, y, l=0.1)
    _, sXY_old, sXX_old = cf(X[:4], y, l=0.1)
    f_incr, sXY_incr, sXX_incr = icf(sXY_old, sXX_old, X[4:], y, l=0.1)
    assert np.allclose(_dense(sXY_incr), _dense(sXY_batch), rtol=1e-12, atol=0)
    assert np.allclose(_dense(sXX_incr), _dense(sXX_batch), rtol=1e-12, atol=0)
    assert np.allclose(f_incr, f_batch, rtol=0, atol=1e-12 * np.abs(f_batch).max())


@pytest.mark.parametrize("cf, icf", [(mosse, imosse), (mccf, imccf)])
def test_forgetting_factor_discounts_the_old_energies(cf, icf):
    X, y = _training_set(k=1)
    _, sXY_old, sXX_old = cf(X[:4], y, l=0.1)
    _, sXY_new, sXX_new = cf(X[4:], y, l=0.1)
    _, sXY, sXX = icf(sXY_old, sXX_old, X[4:], y, l=0.1, f=0.25)
    assert np.allclose(_dense(sXY), 0.25 * _dense(sXY_old) + _dense(sXY_new))
    assert np.allclose(_dense(sXX), 0.25 * _dense(sXX_old) + _dense(sXX_new))
    # forgetting everything leaves the filter of the new images alone
    f_forget, _, _ = icf(sXY_old, sXX_old, X[4:], y, l=0.1, f=0.0)
    f_new, _, _ = cf(X[4:], y, l=0.1)
    assert np.allclose(f_forget, f_new, rtol=0, atol=1e-12)
