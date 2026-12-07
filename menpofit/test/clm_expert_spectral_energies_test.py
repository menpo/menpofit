"""The expert ensemble keeps each expert's spectral energies under their own names, and reads old pickles."""

import pickle

import numpy as np
from menpo.shape import PointCloud

from menpofit.math.correlationfilter import mccf
from menpofit.test.clm_expert_increment_test import _ensemble, _textured_images


def test_the_energies_are_the_ones_named():
    images, shapes = _textured_images(6)
    ensemble = _ensemble(images, shapes)
    # the first expert's patches, as it trained on them
    patches = np.asarray(
        [
            ensemble._extract_patch(image, PointCloud([shape.points[0]]))
            for image, shape in zip(images, shapes)
        ]
    )
    _, sXY, sXX = mccf(patches, ensemble.response)
    np.testing.assert_allclose(ensemble.cross_spectral_energies[0], sXY, rtol=1e-12)
    np.testing.assert_allclose(ensemble.auto_spectral_energies[0], sXX, rtol=1e-12)
    # the auto spectral energy is a Hermitian matrix per frequency (one channel here: real and >= 0)
    assert ensemble.auto_spectral_energies.shape[1:3] == (1, 1)
    assert np.all(ensemble.auto_spectral_energies.real >= -1e-12)
    assert np.allclose(ensemble.auto_spectral_energies.imag, 0, atol=1e-9)


def test_an_ensemble_pickled_with_the_old_names_loads_and_increments():
    images, shapes = _textured_images(12)
    batch = _ensemble(images, shapes)
    old = _ensemble(images[:9], shapes[:9])
    # as an older menpofit stored them: sXY as auto_correlations, sXX as cross_correlations
    old.auto_correlations = old.__dict__.pop("cross_spectral_energies")
    old.cross_correlations = old.__dict__.pop("auto_spectral_energies")
    loaded = pickle.loads(pickle.dumps(old))
    assert not hasattr(loaded, "auto_correlations")
    assert not hasattr(loaded, "cross_correlations")
    np.testing.assert_array_equal(loaded.cross_spectral_energies, old.auto_correlations)
    np.testing.assert_array_equal(loaded.auto_spectral_energies, old.cross_correlations)
    loaded.increment(images[9:], shapes[9:])
    scale = np.abs(batch.fft_padded_filters).max()
    np.testing.assert_allclose(
        loaded.fft_padded_filters, batch.fft_padded_filters, rtol=0, atol=1e-12 * scale
    )
