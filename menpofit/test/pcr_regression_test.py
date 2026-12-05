"""Principal component regression keeps the components that explain the requested
fraction of the variance (about the mean, with a bias), and the optimal linear
regression, which keeps every reduced-rank direction, equals it."""

import numpy as np
import pytest

from menpofit.math import OptimalLinearRegression, PCRRegression
from menpofit.math.regression import _n_components


def regression_data():
    rng = np.random.RandomState(0)
    X = rng.randn(500, 40) + rng.randn(40)  # features with an offset, as image features
    return X, X.dot(rng.randn(40, 6)) + 2.0 + 0.1 * rng.randn(500, 6)


def known_spectrum(singular_values, n_samples=50, n_dims=3):
    rng = np.random.RandomState(2)
    U = np.linalg.qr(rng.randn(n_samples, len(singular_values)))[0]
    V = np.linalg.qr(rng.randn(10, len(singular_values)))[0].T
    X = (U * singular_values).dot(V)
    return X, rng.randn(n_samples, n_dims)


@pytest.mark.parametrize(
    "variance, k",
    # explained variances (s^2) of 4, 3, 2, 1: 16/30, 25/30, 29/30, 1 (the thresholds
    # lie strictly between them)
    [(0.1, 1), (0.5, 1), (0.6, 2), (0.85, 3), (0.9, 3), (0.99, 4), (1.0, 4)],
)
def test_principal_component_regression_keeps_the_explained_variance(variance, k):
    X, Y = known_spectrum(np.array([4.0, 3.0, 2.0, 1.0]))
    regression = PCRRegression(variance=variance, bias=False)
    regression.train(X, Y)
    assert regression.V.shape[0] == k
    # least squares on the rank-k truncation of X
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    X_k = (U[:, :k] * s[:k]).dot(Vt[:k])
    expected = np.linalg.pinv(X_k).dot(Y)
    np.testing.assert_allclose(regression.R, expected, atol=1e-12)
    np.testing.assert_allclose(regression.predict(X), X.dot(expected), atol=1e-12)


def test_a_threshold_reached_up_to_round_off_counts_as_reached():
    # (0.3 + 0.3) / 0.8 rounds to 0.7499999999999999: a threshold of 0.75 is reached by two
    # components
    assert _n_components(np.array([0.3, 0.3, 0.2]), 0.75) == 2
    # a threshold exactly on a cumulative fraction of a computed spectrum (25/30)
    X, Y = known_spectrum(np.array([4.0, 3.0, 2.0, 1.0]))
    regression = PCRRegression(variance=25 / 30, bias=False)
    regression.train(X, Y)
    assert regression.V.shape[0] == 2


@pytest.mark.parametrize("variance", [0.5, 0.9, None])
def test_principal_component_regression_with_a_bias_is_centred(variance):
    X, Y = regression_data()
    X = X * np.linspace(0.2, 3.0, 40)  # unequal variances, so a variance selects
    regression = PCRRegression(variance=variance)
    regression.train(X, Y)
    # PCR of the centred data, keeping the variance about the mean, and its intercept
    x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - x_mean, full_matrices=False)
    explained = np.cumsum(s**2) / np.sum(s**2)
    k = 40 if variance is None else int(np.argmax(explained >= variance)) + 1
    W = (Vt[:k].T / s[:k]).dot(U[:, :k].T.dot(Y - y_mean))
    assert regression.V.shape[0] == k
    np.testing.assert_allclose(regression.R[:-1], W, atol=1e-10)
    np.testing.assert_allclose(regression.R[-1], y_mean - x_mean.dot(W), atol=1e-10)
    # so shifting the features does not change the predictions
    shifted = PCRRegression(variance=variance)
    shifted.train(X + 100.0, Y)
    np.testing.assert_allclose(
        shifted.predict(X[:5] + 100.0), regression.predict(X[:5]), atol=1e-8
    )


def test_principal_component_regression_without_truncation_is_least_squares():
    X, Y = regression_data()
    regression = PCRRegression()
    regression.train(X, Y)
    expected = np.linalg.lstsq(np.hstack((X, np.ones((500, 1)))), Y, rcond=None)[0]
    np.testing.assert_allclose(regression.R, expected, atol=1e-10)
    np.testing.assert_allclose(regression.predict(X[7]), regression.predict(X)[7])


@pytest.mark.parametrize("variance", [None, 0.5, 0.9])
def test_optimal_linear_regression_at_full_rank_equals_pcr(variance):
    # all the non-zero eigenvectors of Z^T Y Y^T Z are kept: they span the columns of
    # Z^T Y, so the least squares on Z V and on Z (PCR) predict the same
    X, Y = regression_data()
    optimal = OptimalLinearRegression(variance=variance)
    optimal.train(X, Y)
    pcr = PCRRegression(variance=variance)
    pcr.train(X, Y)
    np.testing.assert_allclose(optimal.R, pcr.R, atol=1e-9)
    np.testing.assert_allclose(optimal.predict(X[:3]), pcr.predict(X[:3]), atol=1e-9)


def test_optimal_linear_regression_keeps_at_least_one_component():
    X, Y = known_spectrum(np.array([4.0, 3.0, 2.0, 1.0]))
    optimal = OptimalLinearRegression(variance=0.1, bias=False)
    optimal.train(X, Y)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    X_1 = s[0] * np.outer(U[:, 0], Vt[0])
    np.testing.assert_allclose(optimal.R, np.linalg.pinv(X_1).dot(Y), atol=1e-12)
