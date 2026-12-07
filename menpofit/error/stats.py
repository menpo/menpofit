from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast, overload
import numpy as np
from scipy.integrate import simpson

import collections.abc as collections_abc

if TYPE_CHECKING:
    from collections.abc import Sequence
    from numpy.typing import NDArray


def compute_cumulative_error(
    errors: Sequence[float] | NDArray[Any], bins: Sequence[float] | NDArray[Any]
) -> list[float]:
    r"""
    Computes the values of the Cumulative Error Distribution (CED).

    Parameters
    ----------
    errors : `list` of `float`
        The `list` of errors per image.
    bins : `list` of `float`
        The values of the error bins centers at which the CED is evaluated.

    Returns
    -------
    ced : `list` of `float`
        The computed CED.
    """
    errors_arr = np.asarray(errors)
    n_errors = len(errors_arr)
    return [float(np.count_nonzero(errors_arr <= x)) / n_errors for x in bins]


def mad(errors: Sequence[float] | NDArray[Any]) -> float:
    r"""
    Computes the Median Absolute Deviation of a set of errors.

    Parameters
    ----------
    errors : `list` of `float`
        The `list` of errors per image.

    Returns
    -------
    mad : `float`
        The median absolute deviation value.
    """
    errors_arr = np.asarray(errors)
    med = np.median(errors_arr)
    return float(np.median(np.abs(errors_arr - med)))


def area_under_curve_and_failure_rate(
    errors: Sequence[float] | NDArray[Any],
    step_error: float,
    max_error: float,
    min_error: float = 0.0,
) -> tuple[float, float]:
    r"""
    Computes the Area Under the Curve (AUC) and Failure Rate (FR) of a given
    Cumulative Distribution Error (CED).

    Parameters
    ----------
    errors : `list` of `float`
        The `list` of errors per image.
    step_error : `float`
        The sampling step of the error bins of the CED. The bins are evenly
        spaced from `min_error` to exactly `max_error`, as close to this step
        as that allows.
    max_error : `float`
        The maximum error value of the CED: errors above it are failures.
    min_error : `float`
        The minimum error value of the CED.

    Returns
    -------
    auc : `float`
        The Area Under the Curve value, normalised by the length of the
        interval, ``max_error - min_error``, so that 1 means every error is
        at most `min_error`.
    fr : `float`
        The Failure Rate value: the fraction of errors above `max_error`.
    """
    # np.arange(min, max + step, step) went past max_error when it is not a whole number of steps
    n_bins = int(round((max_error - min_error) / step_error)) + 1
    x_axis = np.linspace(min_error, max_error, n_bins)
    ced = np.array(compute_cumulative_error(errors, list(x_axis)))
    return float(simpson(ced, x=x_axis) / (max_error - min_error)), float(1.0 - ced[-1])


_Stats = tuple[float, float, float, float, float, float, float]
_MultiStats = tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]


@overload
def compute_statistical_measures(
    errors: Sequence[Sequence[float]],
    step_error: float,
    max_error: float,
    min_error: float = 0.0,
) -> _MultiStats: ...


@overload
def compute_statistical_measures(
    errors: Sequence[float] | NDArray[Any],
    step_error: float,
    max_error: float,
    min_error: float = 0.0,
) -> _Stats: ...


def compute_statistical_measures(
    errors: Sequence[float] | Sequence[Sequence[float]] | NDArray[Any],
    step_error: float,
    max_error: float,
    min_error: float = 0.0,
) -> _Stats | _MultiStats:
    r"""
    Computes various statistics given a set of errors that correspond to
    multiple images. It can also deal with multiple sets of errors that
    correspond to different methods.

    Parameters
    ----------
    errors : `list` of `float` or `list` of `list` of `float`
        The `list` of errors per image. You can provide a `list` of `lists`
        for the errors of multiple methods.
    step_error : `float`
        The sampling step of the error bins of the CED for computing the Area
        Under the Curve and the Failure Rate.
    max_error : `float`
        The maximum error value of the CED for computing the Area Under the
        Curve and the Failure Rate.
    min_error : `float`
        The minimum error value of the CED for computing the Area Under the
        Curve and the Failure Rate.

    Returns
    -------
    mean : `float` or `list` of `float`
        The mean value.
    mean : `float` or `list` of `float`
        The standard deviation.
    median : `float` or `list` of `float`
        The median value.
    mad : `float` or `list` of `float`
        The mean absolute deviation value.
    max : `float` or `list` of `float`
        The maximum value.
    auc : `float` or `list` of `float`
        The area under the curve value.
    fr : `float` or `list` of `float`
        The failure rate value.
    """
    if isinstance(errors[0], collections_abc.Iterable):
        mean_l: list[float] = []
        std_l: list[float] = []
        median_l: list[float] = []
        mad_l: list[float] = []
        max_l: list[float] = []
        auc_l: list[float] = []
        fail_l: list[float] = []
        for e in cast("Sequence[Sequence[float]]", errors):
            mean_l.append(float(np.mean(e)))
            std_l.append(float(np.std(e)))
            median_l.append(float(np.median(e)))
            mad_l.append(mad(e))
            max_l.append(float(np.max(e)))
            auc_v, fail_v = area_under_curve_and_failure_rate(
                e, step_error=step_error, max_error=max_error, min_error=min_error
            )
            auc_l.append(auc_v)
            fail_l.append(fail_v)
        return mean_l, std_l, median_l, mad_l, max_l, auc_l, fail_l
    flat_errors = cast("Sequence[float]", errors)
    auc_val, fail_val = area_under_curve_and_failure_rate(
        flat_errors, step_error=step_error, max_error=max_error, min_error=min_error
    )
    return (
        float(np.mean(errors)),
        float(np.std(errors)),
        float(np.median(errors)),
        mad(flat_errors),
        float(np.max(errors)),
        auc_val,
        fail_val,
    )
