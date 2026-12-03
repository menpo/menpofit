"""Loading the pretrained fitters: the file is only kept if it is the one that was published."""

from functools import partial

import pytest

import menpo.io as mio
from menpo.shape import bounding_box
from menpofit import io


class Fitter:
    """Stands in for a trained fitter (it has to be defined in a module to be pickled)."""

    def fit_from_bb(self, image, bounding_box, **kwargs):
        return bounding_box, kwargs


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A pretrained fitter 'published' as a file, and the cache of the loader in a temporary folder."""
    release = tmp_path / "release"
    release.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    name = "test_fitter"
    wrapper = partial(
        io.PickleWrappedFitter,
        None,
        (Fitter(),),
        {},
        {"max_iters": 3},
        {},
        image_preprocess=None,
    )
    mio.export_pickle(wrapper, release / io.filename_for_fitter(name))
    monkeypatch.setattr(io, "MENPOFIT_MODELS_URL", release.as_uri())
    monkeypatch.setattr(io, "menpofit_data_dir_path", lambda: cache)
    monkeypatch.setitem(
        io.PRETRAINED_FITTERS_SHA256,
        name,
        io.sha256_of_file(release / io.filename_for_fitter(name)),
    )
    return name, release, cache


def test_a_fitter_is_downloaded_checked_and_kept(published, capsys):
    name, _, cache = published
    fitter = io.load_fitter(name)
    box = bounding_box((0, 0), (1, 1))
    # the fit arguments of the wrapper, and a fitter that was trained already
    assert fitter.fit_from_bb(None, box)[1] == {"max_iters": 3}  # ty: ignore[invalid-argument-type, not-subscriptable]  # a stand-in fitter
    assert (cache / io.filename_for_fitter(name)).exists()
    assert not list(cache.glob("*.part"))
    assert "non-commercial" in capsys.readouterr().out
    # the second time nothing is downloaded
    (published[1] / io.filename_for_fitter(name)).unlink()
    io.load_fitter(name)


def test_a_file_that_is_not_the_published_one_is_not_kept(published, monkeypatch):
    name, _, cache = published
    monkeypatch.setitem(io.PRETRAINED_FITTERS_SHA256, name, "0" * 64)
    with pytest.raises(
        ValueError, match="not the test_fitter fitter that was published"
    ):
        io.load_fitter(name)
    assert list(cache.iterdir()) == []


def test_an_unknown_fitter_says_which_there_are():
    with pytest.raises(ValueError, match="balanced_frontal_face_aam"):
        io.load_fitter("nothing")


def test_the_filename_has_the_binary_version():
    assert io.filename_for_fitter("a") == "a_v{}.pkl".format(io.MENPOFIT_BINARY_VERSION)
