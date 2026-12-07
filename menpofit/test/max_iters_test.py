"""A number of iterations given for all the scales is split over them, and adds up to it."""

import numpy as np
import pytest

from menpofit.checks import check_max_iters


@pytest.mark.parametrize("n_scales", [1, 2, 3, 4])
@pytest.mark.parametrize("total", list(range(12)) + [20])
def test_a_total_is_split_as_evenly_as_possible(total, n_scales):
    per_scale = check_max_iters(total, n_scales)
    assert per_scale.dtype.kind == "i" and per_scale.shape == (n_scales,)
    assert per_scale.sum() == total
    assert per_scale.max() - per_scale.min() <= 1
    # the finer (later) scales take the remainder
    assert np.all(np.diff(per_scale) >= 0)


def test_examples():
    assert check_max_iters(20, 2).tolist() == [10, 10]
    # these rounded half to even: 1 gave no iterations at all, and 3 gave 4
    assert check_max_iters(1, 2).tolist() == [0, 1]
    assert check_max_iters(3, 2).tolist() == [1, 2]
    assert check_max_iters(5, 2).tolist() == [2, 3]
    assert check_max_iters(np.int64(5), 3).tolist() == [1, 2, 2]


def test_a_list_of_one_is_a_total_and_a_list_per_scale_is_kept():
    assert check_max_iters([3], 2).tolist() == [1, 2]
    assert check_max_iters([4, 7], 2).tolist() == [4, 7]
    with pytest.raises(ValueError):
        check_max_iters([1, 2, 3], 2)


def test_a_fit_takes_the_iterations_it_is_given():
    # one iteration over two scales used to run none
    from menpofit.lk.test.gradient_residuals_test import _scene
    from menpofit.lk import LucasKanadeFitter
    from menpofit.transform import DifferentiableAlignmentAffine

    image, template, source, gt = _scene(size=40)
    template.landmarks["PTS"] = source
    fitter = LucasKanadeFitter(
        template,
        group="PTS",
        transform=DifferentiableAlignmentAffine,
        scales=(0.5, 1.0),
        diagonal=None,
    )
    result = fitter.fit_from_shape(image, gt, max_iters=1)
    assert result.n_iters_per_scale == [0, 1]
    assert result.n_iters == 1


def test_a_lucas_kanade_result_counts_its_iterations_once():
    # it subtracted the number of scales twice: 20 iterations were reported as 18
    from menpofit.lk.test.gradient_residuals_test import _scene
    from menpofit.lk import LucasKanadeFitter
    from menpofit.transform import DifferentiableAlignmentAffine

    image, template, source, gt = _scene(size=40)
    template.landmarks["PTS"] = source
    fitter = LucasKanadeFitter(
        template,
        group="PTS",
        transform=DifferentiableAlignmentAffine,
        scales=(0.5, 1.0),
        diagonal=None,
    )
    result = fitter.fit_from_shape(image, gt, max_iters=[3, 4])
    assert result.n_iters_per_scale == [3, 4]
    assert result.n_iters == 7
    # the initial shape, then the reconstruction and the iterations of each scale
    assert len(result.shapes) == 1 + 2 + 7
