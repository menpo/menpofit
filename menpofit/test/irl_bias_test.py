"""The ridge regression's intercept is not penalised: it is given by the means of the
features and targets, so shifting the features only changes the intercept."""

import numpy as np

from menpofit.math import IRLRegression


def regression_data():
    rng = np.random.RandomState(0)
    X = rng.randn(500, 40) + rng.randn(40)
    return X, X.dot(rng.randn(40, 6)) + 2.0 + 0.1 * rng.randn(500, 6)


def test_the_bias_is_not_penalised():
    # shifting the features changes the intercept only, not the predictions
    X, Y = regression_data()
    regression, shifted = IRLRegression(alpha=50.0), IRLRegression(alpha=50.0)
    regression.train(X, Y)
    shifted.train(X + 100.0, Y)
    np.testing.assert_allclose(
        shifted.predict(X[:20] + 100.0), regression.predict(X[:20]), atol=1e-9
    )
    # with a constant target the regression predicts that constant
    constant = IRLRegression(alpha=50.0)
    constant.train(X, np.full((X.shape[0], 2), 7.0))
    np.testing.assert_allclose(constant.predict(X[:5]), 7.0, atol=1e-12)


def test_a_feature_vector_is_predicted_as_a_vector():
    X, Y = regression_data()
    regression = IRLRegression(alpha=3.0)
    regression.train(X, Y)
    np.testing.assert_allclose(regression.predict(X[3]), regression.predict(X)[3])
