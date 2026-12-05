"""A supervised descent cascade cannot be trained incrementally."""

import pytest

from menpofit.sdm import SupervisedDescentFitter
from menpofit.sdm.algorithm import NonParametricNewton


def test_a_supervised_descent_cascade_is_not_trained_incrementally():
    # level k + 1 is trained on the estimates of level k: an incremented cascade cannot
    # equal batch training, so neither the fitter nor its algorithms offer it
    with pytest.raises(NotImplementedError, match="level k \\+ 1"):
        SupervisedDescentFitter([], batch_size=2)
    with pytest.raises(NotImplementedError, match="level k \\+ 1"):
        NonParametricNewton().increment([], [], [])
