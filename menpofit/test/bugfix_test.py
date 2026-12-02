import numpy as np
import pytest
from menpo.shape import PointCloud
from numpy.testing import assert_allclose

from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble
from menpofit.modelinstance import OrthoPDM
from menpofit.sdm import SupervisedDescentFitter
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
    transform = OrthoMDTransform(model, DifferentiableAlignmentSimilarity)
    assert_allclose(transform.transform.source.points, model.model.mean().points)


def test_supervised_descent_fitter_without_an_algorithm_says_so():
    with pytest.raises(ValueError, match="sd_algorithm_cls"):
        SupervisedDescentFitter([], sd_algorithm_cls=None)
