"""The area under the cumulative error curve and the failure rate, against their exact values."""

import numpy as np
import pytest

from menpofit.error import area_under_curve_and_failure_rate


def exact(errors, min_error, max_error):
    # the CED's area over [min, max] is, per error, the length of the part of the interval at or above it
    e = np.asarray(errors)
    covered = np.clip(max_error - np.maximum(e, min_error), 0, None)
    return np.mean(covered) / (max_error - min_error), np.mean(e > max_error)


@pytest.mark.parametrize(
    "step, max_error, min_error",
    [
        (1e-4, 0.08, 0.0),
        (1e-4, 0.07, 0.0),  # np.arange went on to 0.0701
        (3e-4, 0.1, 0.0),  # not a whole number of steps: to 0.1002
        (1e-4, 0.08, 0.02),  # was divided by 0.08, not 0.06
        (1e-3, 0.05, 0.01),
    ],
)
def test_the_area_and_the_failures_are_the_exact_ones(step, max_error, min_error):
    errors = np.random.RandomState(0).rand(500) * 0.12
    auc, failure_rate = area_under_curve_and_failure_rate(
        errors, step_error=step, max_error=max_error, min_error=min_error
    )
    expected_auc, expected_failures = exact(errors, min_error, max_error)
    assert auc == pytest.approx(expected_auc, abs=2 * step / (max_error - min_error))
    assert failure_rate == pytest.approx(expected_failures)
    assert isinstance(auc, float) and isinstance(failure_rate, float)


def test_an_error_at_the_threshold_succeeds_and_one_just_above_fails():
    _, failure_rate = area_under_curve_and_failure_rate(
        [0.07, 0.07000001], step_error=1e-4, max_error=0.07
    )
    assert failure_rate == 0.5
