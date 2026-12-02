from __future__ import annotations

from typing import Any, TYPE_CHECKING, NoReturn
from menpofit.result import (
    ParametricIterativeResult,
    MultiScaleParametricIterativeResult,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.image.base import Image
    from menpo.shape.pointcloud import PointCloud


class LucasKanadeAlgorithmResult(ParametricIterativeResult):
    r"""
    Class for storing the iterative result of a Lucas-Kanade Image Alignment
    optimization algorithm.

    Parameters
    ----------
    shapes : `list` of `menpo.shape.PointCloud`
        The `list` of shapes per iteration. The first and last members
        correspond to the initial and final shapes, respectively.
    homogeneous_parameters : `list` of ``(n_parameters,)`` `ndarray`
        The `list` of parameters of the homogeneous transform per iteration.
        The first and last members correspond to the initial and final
        shapes, respectively.
    initial_shape : `menpo.shape.PointCloud` or ``None``, optional
        The initial shape from which the fitting process started. If
        ``None``, then no initial shape is assigned.
    image : `menpo.image.Image` or `subclass` or ``None``, optional
        The image on which the fitting process was applied. Note that a copy
        of the image will be assigned as an attribute. If ``None``, then no
        image is assigned.
    gt_shape : `menpo.shape.PointCloud` or ``None``, optional
        The ground truth shape associated with the image. If ``None``, then no
        ground truth shape is assigned.
    costs : `list` of `float` or ``None``, optional
        The `list` of cost per iteration. If ``None``, then it is assumed that
        the cost function cannot be computed for the specific algorithm.
    """

    def __init__(
        self,
        shapes: Sequence[Any],
        homogeneous_parameters: Sequence[Any],
        initial_shape: PointCloud | None = None,
        image: Image | None = None,
        gt_shape: PointCloud | None = None,
        costs: Sequence[float] | None = None,
    ) -> None:
        super(LucasKanadeAlgorithmResult, self).__init__(
            shapes=shapes,
            shape_parameters=homogeneous_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )
        self._homogeneous_parameters = homogeneous_parameters

    @property
    def homogeneous_parameters(self) -> Sequence[Any]:
        r"""
        Returns the `list` of parameters of the homogeneous transform
        obtained at each iteration of the fitting process. The `list`
        includes the parameters of the `initial_shape` (if it exists) and
        `final_shape`.

        :type: `list` of ``(n_params,)`` `ndarray`
        """
        return self._shape_parameters


class LucasKanadeResult(MultiScaleParametricIterativeResult):
    r"""
    Class for storing the multi-scale iterative fitting result of an ATM. It
    holds the shapes, shape parameters and costs per iteration.

    Parameters
    ----------
    results : `list` of :map:`ATMAlgorithmResult`
        The `list` of optimization results per scale.
    scales : `list` or `tuple`
        The `list` of scale values per scale (low to high).
    affine_transforms : `list` of `menpo.transform.Affine`
        The list of affine transforms per scale that transform the shapes into
        the original image space.
    scale_transforms : `list` of `menpo.shape.Scale`
        The list of scaling transforms per scale.
    image : `menpo.image.Image` or `subclass` or ``None``, optional
        The image on which the fitting process was applied. Note that a copy
        of the image will be assigned as an attribute. If ``None``, then no
        image is assigned.
    gt_shape : `menpo.shape.PointCloud` or ``None``, optional
        The ground truth shape associated with the image. If ``None``, then no
        ground truth shape is assigned.
    """

    def __init__(
        self,
        results: Sequence[Any],
        scales: Sequence[Any],
        affine_transforms: Sequence[Any],
        scale_transforms: Sequence[Any],
        image: Image | None = None,
        gt_shape: PointCloud | None = None,
    ) -> None:
        super(LucasKanadeResult, self).__init__(
            results=results,
            scales=scales,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            image=image,
            gt_shape=gt_shape,
        )
        # Create parameters list
        self._homogeneous_parameters: list[Any] = []
        for r in results:
            self._homogeneous_parameters += r.homogeneous_parameters
        # Correct n_iters
        self._n_iters -= len(scales)

    @property
    def homogeneous_parameters(self) -> Sequence[Any]:
        r"""
        Returns the `list` of parameters of the homogeneous transform
        obtained at each iteration of the fitting process. The `list`
        includes the parameters of the `initial_shape` (if it exists) and
        `final_shape`.

        :type: `list` of ``(n_params,)`` `ndarray`
        """
        return self._homogeneous_parameters

    @property
    def shape_parameters(self) -> NoReturn:
        # Use homogeneous_parameters instead.
        raise AttributeError
