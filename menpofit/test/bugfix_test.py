import numpy as np
import pytest
from menpo.shape import PointCloud
from numpy.testing import assert_allclose

from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble
from menpofit.modelinstance import OrthoPDM
from menpofit.sdm import SupervisedDescentFitter
from menpofit.sdm.algorithm import NonParametricNewton
from menpofit.transform import DifferentiableAlignmentSimilarity, OrthoMDTransform


def test_n_sample_offsets_of_an_array_of_offsets():
    # this used to raise "the truth value of an array is ambiguous"
    ensemble = object.__new__(CorrelationFilterExpertEnsemble)
    ensemble.sample_offsets = np.array([[0, 0], [1, 1], [2, 2]])
    assert ensemble.n_sample_offsets == 3
    ensemble.sample_offsets = None
    assert ensemble.n_sample_offsets == 1


def test_model_driven_transform_source_defaults_to_the_mean_of_the_model():
    # this used to give None to the transform class
    rs = np.random.RandomState(0)
    shapes = [
        PointCloud(rs.randn(10, 2) + 2 * np.arange(10)[:, None]) for _ in range(12)
    ]
    model = OrthoPDM(shapes)
    # a similarity has no d_dl: it is not an AlignmentWarp, but construction does not need one
    transform = OrthoMDTransform(model, DifferentiableAlignmentSimilarity)  # ty: ignore[invalid-argument-type]
    aligner, mean = transform.transform, model.model.mean()
    assert isinstance(aligner, DifferentiableAlignmentSimilarity)
    assert isinstance(mean, PointCloud)
    assert_allclose(aligner.source.points, mean.points)


def test_supervised_descent_fitter_without_an_algorithm_says_so():
    with pytest.raises(ValueError, match="sd_algorithm_cls"):
        SupervisedDescentFitter([], sd_algorithm_cls=None)


def test_a_supervised_descent_cascade_is_not_trained_incrementally():
    # level k + 1 is trained on the estimates of level k: an incremented cascade cannot
    # equal batch training, so neither the fitter nor its algorithms offer it
    with pytest.raises(NotImplementedError, match="level k \\+ 1"):
        SupervisedDescentFitter([], batch_size=2)
    with pytest.raises(NotImplementedError, match="level k \\+ 1"):
        NonParametricNewton().increment([], [], [])


def test_ecc_normalises_the_images_to_zero_mean_and_unit_norm():
    # this used to call Image.normalize_norm_inplace, which menpo no longer has
    from menpo.image import Image

    from menpofit.lk import ECC

    image = Image(np.random.RandomState(0).rand(2, 6, 6))
    pixels = image.pixels.copy()
    normalised = ECC()._normalise_images(image)
    assert_allclose(normalised.pixels.mean(), 0, atol=1e-12)
    assert_allclose(np.linalg.norm(normalised.pixels), 1)
    assert_allclose(image.pixels, pixels)  # the image it was given is not changed


def test_masked_atm_instance_uses_the_patch_shape_of_its_scale():
    # this used to give build_patch_reference_frame the list of the patch shapes of all the scales
    import menpo.io as mio

    from menpofit import atm
    from menpofit.test.models_smoke_test import PATCH, build_atm

    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    training = [
        image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)
    ]
    model = build_atm(atm.MaskedATM, PATCH)(training).atm
    for scale_index in range(model.n_scales):
        assert model.instance(scale_index=scale_index).n_dims == 2
        assert model.random_instance(scale_index=scale_index).n_dims == 2


@pytest.mark.parametrize("step", [3, np.int64(3)])
def test_an_int_sampling_is_a_sub_sampling_step(step):
    # a plain int used to select the single pixel with that index (and check_sampling refused it)
    from types import SimpleNamespace

    from menpo.image import MaskedImage

    from menpofit.aam.algorithm.lk import LucasKanadeBaseInterface
    from menpofit.checks import check_sampling

    assert check_sampling(step, 2) == [step, step]
    interface = object.__new__(LucasKanadeBaseInterface)
    interface.template = MaskedImage.init_blank((2, 5), n_channels=1)  # 10 pixels
    interface.transform = SimpleNamespace(n_parameters=2)  # ty: ignore[invalid-assignment]  # all the mask needs
    interface._build_sampling_mask(step)
    assert list(interface.i_mask) == [0, 3, 6, 9]
