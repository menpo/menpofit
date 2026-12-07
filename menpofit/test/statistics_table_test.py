"""menpofit.visualize.statistics_table."""

import numpy as np
import pandas as pn

from menpofit.visualize import statistics_table


def test_the_table_reports_each_method_to_the_precision_asked() -> None:
    rng = np.random.RandomState(0)
    errors = [[float(e) for e in rng.rand(50) * scale] for scale in (0.1, 0.05)]
    before = pn.get_option("display.precision")
    tab = statistics_table(errors, ["a", "b"], 0.1, 0.01, precision=3, sort_by="auc")
    # it set pandas' "precision" option, which every pandas since 1.3 rejects as ambiguous, and it changed how every
    # other table printed
    assert pn.get_option("display.precision") == before
    assert list(tab.index) == ["b", "a"]  # the higher area under the curve first
    assert list(tab.columns) == ["mean", "std", "median", "mad", "max", "auc", "fr"]
    assert tab.loc["a", "mean"] == round(float(np.mean(errors[0])), 3)
    assert np.allclose(tab.to_numpy(), np.round(tab.to_numpy(), 3))
