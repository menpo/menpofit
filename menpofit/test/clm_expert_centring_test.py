import numpy as np
import pytest
from menpo.image import Image
from menpo.shape import PointCloud
from scipy.ndimage import gaussian_filter

from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble


@pytest.mark.parametrize("patch_shape", [(8, 8), (17, 17), (8, 7)])
def test_expert_response_peaks_where_the_desired_response_does(patch_shape):
    # images with a distinctive blob at the landmark: on the training images
    # the response must peak where the desired (Gaussian) response does
    rng = np.random.RandomState(0)
    yy, xx = np.mgrid[:80, :80]
    images, shapes = [], []
    for _ in range(20):
        centre = 40.0 + rng.randint(-4, 5, size=2)
        blob = np.exp(-((yy - centre[0]) ** 2 + 0.5 * (xx - centre[1]) ** 2) / 4.0)
        pixels = gaussian_filter(rng.randn(80, 80), 1.0) + 3 * blob
        images.append(Image(pixels[None]))
        shapes.append(PointCloud(centre[None]))
    context_shape = (2 * patch_shape[0], 2 * patch_shape[1])
    ensemble = CorrelationFilterExpertEnsemble(
        images, shapes, patch_shape=patch_shape, context_shape=context_shape
    )
    desired = np.unravel_index(np.argmax(ensemble.response[0]), patch_shape)
    for image, shape in zip(images[:5], shapes[:5]):
        response = ensemble.predict_response(image, shape)[0, 0]
        assert np.unravel_index(np.argmax(response), patch_shape) == desired
