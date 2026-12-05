"""What the type checker is told: mypy and ty check the `assert_type` calls (they do nothing when the tests run), so
a change that loosens a type to `Any` or narrows it wrongly fails the type check."""

from typing import assert_type

from menpo.model import PCAModel
from menpo.shape import PointCloud

from menpofit.aam.algorithm.lk import (
    LucasKanadeLinearInterface,
    LucasKanadePatchInterface,
    LucasKanadeStandardInterface,
)
from menpofit.atm.algorithm import ATMLucasKanadeLinearInterface
from menpofit.differentiable import ParametricWarp
from menpofit.modelinstance import OrthoPDM
from menpofit.transform import LinearOrthoMDTransform, OrthoMDTransform


def test_an_interface_is_typed_by_the_warp_it_drives() -> None:
    def types(  # only for the type checkers
        standard: LucasKanadeStandardInterface[OrthoMDTransform],
        linear: LucasKanadeLinearInterface,
        patch: LucasKanadePatchInterface,
        atm_linear: ATMLucasKanadeLinearInterface,
        any_warp: LucasKanadeStandardInterface,
    ) -> None:
        assert_type(standard.transform, OrthoMDTransform)
        assert_type(linear.transform, LinearOrthoMDTransform)
        assert_type(patch.transform, OrthoPDM)
        assert_type(atm_linear.transform, LinearOrthoMDTransform)
        # a bare interface drives any ParametricWarp
        assert_type(any_warp.transform, ParametricWarp)
        assert_type(standard.shape_model, PCAModel[PointCloud])
