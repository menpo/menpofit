"""The held-out residual of an appearance model, and the MAP prior weight that the AAM fitters take from it."""

from typing import Any

import numpy as np
import pytest

import menpo.io as mio
from menpofit.aam import HolisticAAM, LucasKanadeAAMFitter
from menpofit.aam.algorithm import lk
from menpofit.residual import HeldOutResidual

GROUP = "PTS"


def low_rank_plus_noise(noise: np.ndarray, rank: int = 3, seed: int = 1) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n, d = noise.shape
    basis = np.linalg.qr(rng.randn(d, rank))[0].T
    return 10 * rng.randn(n, rank) @ basis + noise


def test_the_variance_and_dimensions_of_independent_noise():
    rng = np.random.RandomState(0)
    n, d, sigma2 = 200, 400, 0.25
    samples = low_rank_plus_noise(np.sqrt(sigma2) * rng.randn(n, d))
    residual = HeldOutResidual.init_from_samples(samples, max_components=10)
    # beyond the 3 components of the signal, the residual is the noise: a held-out sample's is a little larger than
    # sigma^2 (the PCA of the other folds has fitted noise directions it cannot share), and all d dimensions are
    # independent
    assert residual.variance[3] == pytest.approx(sigma2, rel=0.1)
    # with no components, the signal (variance 3 x 100 spread over d dimensions) is in the residual too
    assert residual.variance[0] == pytest.approx(sigma2 + 300 / d, rel=0.1)
    assert residual.effective_dimensions[3] == pytest.approx(d, rel=0.15)
    # so (almost) no tempering: the weight is the variance
    assert residual.tempered_variance(3) == pytest.approx(sigma2, rel=0.2)


def test_correlated_noise_has_fewer_effective_dimensions():
    # noise that is the same on blocks of 8 dimensions: d / 8 independent ones
    rng = np.random.RandomState(0)
    n, d, block = 200, 400, 8
    noise = np.repeat(rng.randn(n, d // block), block, axis=1)
    residual = HeldOutResidual.init_from_samples(
        low_rank_plus_noise(noise), max_components=10
    )
    assert residual.effective_dimensions[3] == pytest.approx(d / block, rel=0.15)
    assert residual.tempered_variance(3) == pytest.approx(
        residual.variance[3] * d / residual.effective_dimensions[3]
    )
    # a fit that samples half of the dimensions has half the tempering
    assert residual.tempered_variance(3, n_sampled=d // 2) == pytest.approx(
        residual.tempered_variance(3) / 2
    )


def test_the_variance_decreases_with_the_components_and_beyond_them_is_the_last():
    rng = np.random.RandomState(0)
    residual = HeldOutResidual.init_from_samples(rng.randn(30, 50), max_components=5)
    assert residual.max_components == 5
    assert np.all(np.diff(residual.variance) <= 0)
    assert residual.tempered_variance(40) == residual.tempered_variance(5)


def test_too_few_samples_is_an_error():
    with pytest.raises(ValueError):
        HeldOutResidual.init_from_samples(np.ones((3, 10)))


@pytest.fixture(scope="module")
def images() -> list[Any]:
    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    return [image.rotate_ccw_about_centre(a).rescale(0.5) for a in (-6, -3, 0, 3, 6, 9)]


@pytest.fixture(scope="module")
def aam(images: list[Any]) -> HolisticAAM:
    return HolisticAAM(
        images,
        group=GROUP,
        scales=(0.5, 1.0),
        diagonal=50,
        max_shape_components=3,
        max_appearance_components=4,
        verbose=False,
    )


def test_an_aam_records_the_held_out_residual_of_each_appearance_model(aam):
    assert len(aam.appearance_residuals) == aam.n_scales
    for residual, model in zip(aam.appearance_residuals, aam.appearance_models):
        assert residual.n_features == model.n_features
        assert residual.max_components <= model.n_components


def test_the_fitter_weighs_the_priors_by_the_held_out_residual(aam):
    fitter = LucasKanadeAAMFitter(aam, n_shape=3, n_appearance=2, sampling=[1, 2])
    for algorithm, residual in zip(fitter.algorithms, aam.appearance_residuals):
        expected = residual.tempered_variance(
            2, n_sampled=len(algorithm.interface.i_mask)
        )
        assert algorithm.prior_weight == expected
        # the shape prior is the weight over the shape model's eigenvalues (none on the similarity parameters)
        L = algorithm.interface.shape_model.eigenvalues
        np.testing.assert_allclose(algorithm.s2_inv_L[-len(L) :], expected / L)
        np.testing.assert_allclose(
            algorithm.s2_inv_S, expected / algorithm.appearance_model.eigenvalues
        )


def test_a_given_prior_weight_is_used(aam):
    fitter = LucasKanadeAAMFitter(
        aam,
        lk_algorithm_cls=lk.AlternatingInverseCompositional,
        prior_weight=[2.0, 3.0],
    )
    assert [a.prior_weight for a in fitter.algorithms] == [2.0, 3.0]
    np.testing.assert_allclose(
        fitter.algorithms[1].s2_inv_S,
        3.0 / fitter.algorithms[1].appearance_model.eigenvalues,
    )


def test_an_aam_without_held_out_residuals_warns_and_uses_the_noise_variance(aam):
    from copy import copy

    old = copy(aam)
    del old.appearance_residuals  # as an AAM pickled by an older menpofit
    with pytest.warns(UserWarning, match="held-out residual"):
        fitter = LucasKanadeAAMFitter(old, n_appearance=2)
    for algorithm in fitter.algorithms:
        assert algorithm.prior_weight is None
        np.testing.assert_allclose(
            algorithm.s2_inv_S,
            algorithm.appearance_model.noise_variance()
            / algorithm.appearance_model.eigenvalues,
        )
