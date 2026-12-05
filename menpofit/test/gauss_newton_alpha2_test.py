"""The default Hessian penalty of the Gauss-Newton regression keeps its pseudo-inverse from
amplifying the near-zero singular values of J."""

import numpy as np

from menpofit.math import IIRLRegression


def test_the_default_hessian_penalty_keeps_held_out_predictions_bounded():
    # nearly collinear displacements leave J with a tiny singular value, which an
    # unregularised pseudo-inverse turns into a huge gain on the noise of new features
    rng = np.random.RandomState(4)
    J = 0.1 * rng.randn(4, 50)

    def data(n):
        B = rng.randn(n, 3)
        Y = np.hstack((B, B[:, :1] + 1e-3 * rng.randn(n, 1)))
        return Y.dot(J) + 0.5 + 0.01 * rng.randn(n, 50), Y

    X, Y = data(300)
    X_test, Y_test = data(100)
    regression = IIRLRegression(alpha=1.0)
    regression.train(X, Y)
    assert np.sqrt(np.mean((regression.predict(X_test) - Y_test) ** 2)) < 0.1
