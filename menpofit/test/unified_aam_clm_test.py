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


@pytest.fixture(scope="module")
def tiny_unified_model():
    import menpo.io as mio

    from menpo.shape import PointCloud

    from menpofit.unified_aam_clm import UnifiedAAMCLM

    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    images = [image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6)]
    # jitter the landmarks so the shape model has residual (noise) variance
    rng = np.random.RandomState(0)
    for i in images:
        points = i.landmarks["PTS"].points
        i.landmarks["PTS"] = PointCloud(points + 0.5 * rng.randn(*points.shape))
    model = UnifiedAAMCLM(
        images,
        group="PTS",
        scales=(1.0,),
        diagonal=50,
        patch_shape=(5, 5),
        context_shape=(10, 10),
        response_covariance=2,
        max_shape_components=3,
        max_appearance_components=3,
    )
    return model, images


def test_mean_shift_kernel_is_the_landmark_noise_of_the_shape_model(tiny_unified_model):
    from menpofit.unified_aam_clm import UnifiedAAMCLMFitter

    model, images = tiny_unified_model
    fitter = UnifiedAAMCLMFitter(
        model, algorithm_cls=ProjectOutRegularisedLandmarkMeanShift
    )
    algorithm = fitter.algorithms[0]
    # landmarks = shape model + N(0, rho2 I): the kernel is that Gaussian
    rho2 = algorithm.pdm.model.noise_variance()
    grid = algorithm._sampling_grid
    expected = np.exp(-0.5 * (grid**2).sum(axis=-1) / rho2) / (2 * np.pi * rho2)
    assert np.allclose(algorithm._kernel_grid, expected, rtol=1e-12, atol=0)
    result = fitter.fit_from_shape(images[0], images[0].landmarks["PTS"], max_iters=2)
    assert np.all(np.isfinite(result.final_shape.points))


def test_experts_are_trained_on_the_documented_desired_response(tiny_unified_model):
    model, _ = tiny_unified_model
    assert all(e.response_covariance == 2 for e in model.expert_ensembles)
