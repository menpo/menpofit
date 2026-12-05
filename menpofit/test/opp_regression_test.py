"""Orthogonal Procrustes regression: the closest orthonormal map from the features to
the targets, optionally on whitened features (the same whitening in training and
prediction)."""

import numpy as np

from menpofit.math import OPPRegression


def regression_data():
    rng = np.random.RandomState(0)
    X = rng.randn(500, 40) + rng.randn(40)
    return X, X.dot(rng.randn(40, 6)) + 2.0 + 0.1 * rng.randn(500, 6)


def test_whitened_procrustes_regression_uses_one_transform():
    X, Y = regression_data()
    regression = OPPRegression(whiten=True)
    regression.train(X, Y)
    # the whitening from the SVD of the features (the signs of its columns do not change
    # the predictions), and the Procrustes solution on the whitened features
    Xb = np.hstack((X, np.ones((500, 1))))
    _, s, Vt = np.linalg.svd(Xb, full_matrices=False)
    Z = Xb.dot(Vt.T * (np.sqrt(500 - 1) / s))
    U, _, Wt = np.linalg.svd(Z.T.dot(Y), full_matrices=False)
    np.testing.assert_allclose(regression.predict(X), Z.dot(U.dot(Wt)), atol=1e-10)
    np.testing.assert_allclose(regression.predict(X[4]), regression.predict(X)[4])
    # the whitened training features have an identity (uncentred) covariance
    assert regression.whitening is not None
    Z = Xb.dot(regression.whitening)
    np.testing.assert_allclose(Z.T.dot(Z) / (500 - 1), np.eye(Z.shape[1]), atol=1e-10)


def test_procrustes_regression_is_the_closest_orthonormal_map():
    X, Y = regression_data()
    regression = OPPRegression(bias=False)
    regression.train(X, Y)
    R = regression.R
    np.testing.assert_allclose(R.T.dot(R), np.eye(Y.shape[1]), atol=1e-12)
    # no orthonormal perturbation of R fits better
    rng = np.random.RandomState(3)
    best = np.linalg.norm(X.dot(R) - Y)
    for _ in range(5):
        Q = np.linalg.qr(R + 0.01 * rng.randn(*R.shape))[0]
        assert np.linalg.norm(X.dot(Q) - Y) > best
