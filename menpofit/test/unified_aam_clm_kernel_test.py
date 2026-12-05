import numpy as np
import pytest

from menpofit.unified_aam_clm.algorithm import ProjectOutRegularisedLandmarkMeanShift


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
