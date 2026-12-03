"""The ridge regression of the SDM and the AAM's supervised descent.

Its solution only depends on ``X^T X`` and ``X^T Y``, which are sums over the samples, so
incrementing a regression with new samples gives exactly the model of training on all of them.
"""

import numpy as np
import pytest

from menpofit.math import IRLRegression


def normal_equations(X, Y, alpha, bias):
    """The ridge solution from the normal equations, with a general solver."""
    if bias:
        X = np.hstack((X, np.ones((X.shape[0], 1))))
    A = X.T.dot(X)
    A[np.diag_indices_from(A)] += alpha
    return np.linalg.solve(A, X.T.dot(Y))


def regression_data():
    rng = np.random.RandomState(0)
    X = rng.randn(500, 40)
    return X, X.dot(rng.randn(40, 6)) + 0.1 * rng.randn(500, 6)


@pytest.mark.parametrize("bias", [True, False])
def test_train_and_increment_equal_the_normal_equations(bias):
    X, Y = regression_data()
    expected = normal_equations(X, Y, 3.0, bias)
    full = IRLRegression(alpha=3.0, bias=bias)
    full.train(X, Y)
    incremented = IRLRegression(alpha=3.0, bias=bias, incrementable=True)
    incremented.train(X[:100], Y[:100])
    for start in range(100, 500, 70):  # the last batch is smaller
        incremented.increment(X[start : start + 70], Y[start : start + 70])
    assert full.W is not None and incremented.W is not None
    np.testing.assert_allclose(full.W, expected, atol=1e-10)
    np.testing.assert_allclose(incremented.W, expected, atol=1e-10)
    np.testing.assert_allclose(incremented.predict(X), full.predict(X), atol=1e-9)


def test_float32_features_give_a_float32_model():
    X, Y = regression_data()
    X32 = X.astype(np.float32)
    regression = IRLRegression(alpha=3.0)
    regression.train(X32, Y)
    assert regression.W is not None
    assert regression.W.dtype == np.float32
    expected = normal_equations(X32.astype(np.float64), Y, 3.0, True)
    np.testing.assert_allclose(regression.W, expected, atol=1e-4)


def test_only_an_incrementable_regression_is_incremented():
    X, Y = regression_data()
    regression = IRLRegression(alpha=3.0)
    regression.train(X, Y)
    with pytest.raises(ValueError, match="not incrementable"):
        regression.increment(X, Y)


def test_a_singular_problem_asks_for_a_ridge_penalty():
    rng = np.random.RandomState(0)
    X, Y = rng.randn(10, 30), rng.randn(10, 2)  # fewer samples than features
    with pytest.raises(np.linalg.LinAlgError, match="ridge"):
        IRLRegression(alpha=0.0).train(X, Y)
    IRLRegression(alpha=1.0).train(X, Y)
