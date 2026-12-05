import numpy as np
import pytest

from menpofit.unified_aam_clm.algorithm import (
    AlternatingRegularisedLandmarkMeanShift,
    ProjectOutRegularisedLandmarkMeanShift,
)


class _Parameters:
    # stands in for the transform: only its parameter vector is used
    def __init__(self, p):
        self.p = p

    def as_vector(self):
        return self.p


def _linear_problem(cls, seed=0):
    # residuals that are linear in the parameters, so the cost is quadratic and
    # the Gauss-Newton step from p0 lands on its minimum
    rng = np.random.RandomState(seed)
    n_pixels, n_appearance, n_points2, n_params = 30, 3, 12, 7
    algorithm = object.__new__(cls)
    algorithm._U_m = rng.randn(n_pixels, n_appearance)
    algorithm._pinv_U = np.linalg.pinv(algorithm._U_m).T
    projection = np.eye(n_pixels) - algorithm._U_m.dot(algorithm._pinv_U.T)
    J_aam = projection.dot(rng.randn(n_pixels, n_params))
    J_clm = rng.randn(n_points2, n_params)
    algorithm._inv_sigma2 = 1 / 0.3
    algorithm._inv_rho2 = 1 / 2.5
    j_aam = algorithm._inv_sigma2 * J_aam
    h_aam = j_aam.T.dot(J_aam)
    algorithm._j_clm = algorithm._inv_rho2 * J_clm
    algorithm._h_clm = algorithm._j_clm.T.dot(J_clm)
    algorithm._j_prior = np.hstack((np.zeros(4), rng.rand(n_params - 4) + 0.5))
    p0 = rng.randn(n_params)
    algorithm.transform = _Parameters(p0)
    e_aam0 = rng.randn(n_pixels)
    e_clm0 = rng.randn(n_points2)

    def cost(dp, a, prior):
        algorithm.transform.p = p0 + dp
        c = algorithm._cost(e_aam0 - J_aam.dot(dp), e_clm0 - J_clm.dot(dp), a, prior)
        algorithm.transform.p = p0
        return c

    def step(a, prior):
        h = algorithm._gauss_newton_matrix(h_aam, a, prior)
        b = algorithm._descent_direction(j_aam, e_aam0, e_clm0, a, prior)
        return np.linalg.solve(h, b)

    return cost, step, n_params


def _numerical_gradient(cost, dp, n_params, h=1e-6):
    gradient = np.zeros(n_params)
    for i in range(n_params):
        e = np.zeros(n_params)
        e[i] = h
        gradient[i] = (cost(dp + e) - cost(dp - e)) / (2 * h)
    return gradient


@pytest.mark.parametrize(
    "cls",
    [ProjectOutRegularisedLandmarkMeanShift, AlternatingRegularisedLandmarkMeanShift],
)
@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("a", [0.2, 0.5, 0.9])
def test_step_is_the_gauss_newton_step_of_the_reported_cost(cls, prior, a):
    cost, step, n_params = _linear_problem(cls)
    dp = step(a, prior)
    at_start = _numerical_gradient(lambda x: cost(x, a, prior), 0 * dp, n_params)
    at_step = _numerical_gradient(lambda x: cost(x, a, prior), dp, n_params)
    # the step goes to the minimum of the (quadratic) cost
    assert np.abs(at_step).max() < 1e-6 * np.abs(at_start).max()
