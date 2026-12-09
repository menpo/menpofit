r"""Fitting a 3D Morphable Model to an image from its landmarks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.feature import no_op
from menpo.shape import PointCloud
from menpo.transform import UniformScale

from menpofit.fitter import MultiScaleParametricFitter, align_shape_with_bounding_box
from menpofit.morphable_model.algorithm.lk import (
    MorphableModelLucasKanade,
    ProjectOutForwardAdditive,
)
from menpofit.morphable_model.result import MorphableModelFitterResult

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo.shape import PointDirectedGraph
    from menpo.transform import Affine, NonUniformScale, UniformScale
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray

    from menpofit.morphable_model.result import MorphableModelResult


class MorphableModelFitter(MultiScaleParametricFitter):
    r"""Fits a 3D Morphable Model to an image, starting from the image's landmarks.

    As an AAM fitter, it takes the image as it is: the image is rescaled so
    that its landmarks' bounding box has the model's ``diagonal`` (if the
    model has one), and the model's ``holistic_features`` are computed, before
    the fit; the result is mapped back to the image. A morphable model's
    texture is of one image scale and one kind of features, so it is fitted
    at one scale.

    The camera is first estimated from the landmarks (a perspective camera,
    from the model's landmarks by PnP), then the shape, the camera and (for
    some algorithms) the texture are optimised together.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`
        The model.
    algorithm_cls : `type`, optional
        The algorithm: :map:`ProjectOutForwardAdditive` (the default) or
        :map:`SimultaneousForwardAdditive`.
    **algorithm_kwargs
        The algorithm's parameters (``n_samples``, the term weights, ``eps``,
        ``seed``...), as :map:`MorphableModelLucasKanade` takes them. The
        focal length is an argument of each fit.
    """

    def __init__(
        self,
        model: ColouredMorphableModel,
        algorithm_cls: type[MorphableModelLucasKanade] = ProjectOutForwardAdditive,
        **algorithm_kwargs: Any,
    ) -> None:
        self.model = model
        features = no_op if model.holistic_features is None else model.holistic_features
        super().__init__(
            scales=[1.0],
            reference_shape=frontal_landmarks(model),
            holistic_features=[features],
            algorithms=[algorithm_cls(model, **algorithm_kwargs)],
        )

    @property
    def algorithm(self) -> MorphableModelLucasKanade:
        r"""The algorithm.

        :type: :map:`MorphableModelLucasKanade`
        """
        return self.algorithms[0]

    def _rescale_to_reference(self, image: Image, group: str) -> Image:
        # as itwmm: the landmarks' bounding box at the model's diagonal. The scale is exactly uniform (Image.rescale
        # scales each axis so that its first and last pixel centres stay at the edges, a little differently for a
        # non-square image), so that a camera of the rescaled image maps exactly to one of the image
        if self.model.diagonal is None:
            return image.copy()
        scale = self.model.diagonal / float(
            np.linalg.norm(image.landmarks[group].range())
        )
        shape = np.ceil(np.array(image.shape) * scale).astype(int)
        return image.warp_to_shape(
            tuple(shape), UniformScale(1.0 / scale, 2), mode="nearest"
        )

    def fit_from_shape(  # type: ignore[override]  # the camera's arguments instead of **kwargs  # ty: ignore[incompatible-method-override]
        self,
        image: Image,
        initial_shape: PointCloud,
        max_iters: int = 20,
        gt_shape: PointCloud | None = None,
        return_costs: bool = False,
        focal_length: float | None = None,
        optimise_focal_length: bool | None = None,
        initial_shape_parameters: NDArray[Any] | None = None,
        fit_landmarks: bool = True,
    ) -> MorphableModelFitterResult:
        r"""Fit the model to an image from its landmarks.

        Parameters
        ----------
        image : `menpo.image.Image`
            The image.
        initial_shape : `menpo.shape.PointCloud`
            The image's landmarks, (row, column), one per model landmark. They
            give the initial camera and are the landmark term's target.
        max_iters : `int`, optional
            The most iterations.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The image's true landmarks, for the result's landmark errors.
        return_costs : `bool`, optional
            Whether the result has the cost of each iteration's parameters,
            and its terms.
        focal_length : `float` or ``None``, optional
            The camera's focal length in the image's pixels, if known.
            ``None`` starts from the larger side of the image fitted (the
            rescaled one).
        optimise_focal_length : `bool` or ``None``, optional
            Whether to optimise the focal length. ``None`` optimises it unless
            ``focal_length`` is given.
        initial_shape_parameters : ``(n_shape,)`` `ndarray` or ``None``, optional
            The shape model's normalised weights to start from; the mean shape
            if ``None``.
        fit_landmarks : `bool`, optional
            Whether the landmarks are the landmark term's target; if not, they
            only give the initial camera and the image term alone drives the
            fit.

        Returns
        -------
        result : :map:`MorphableModelFitterResult`
        """
        images, initial_shapes, gt_shapes, affine_transforms, scale_transforms = (
            self._prepare_image(image, initial_shape, gt_shape=gt_shape)
        )
        if focal_length is not None:
            # in the pixels of the image fitted
            to_image = scale_transforms[0].compose_before(affine_transforms[0])
            focal_length = focal_length / to_image.h_matrix[0, 0]
        algorithm_results = self._fit(
            images=images,
            initial_shape=initial_shapes[0],
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            gt_shapes=gt_shapes,
            max_iters=max_iters,
            return_costs=return_costs,
            focal_length=focal_length,
            optimise_focal_length=optimise_focal_length,
            initial_shape_parameters=initial_shape_parameters,
            fit_landmarks=fit_landmarks,
        )
        return self._fitter_result(
            image=image,
            algorithm_results=algorithm_results,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            gt_shape=gt_shape,
        )

    def fit_from_bb(  # type: ignore[override]  # the camera's arguments instead of **kwargs  # ty: ignore[incompatible-method-override]
        self,
        image: Image,
        bounding_box: PointDirectedGraph,
        max_iters: int = 20,
        gt_shape: PointCloud | None = None,
        return_costs: bool = False,
        focal_length: float | None = None,
        optimise_focal_length: bool | None = None,
    ) -> MorphableModelFitterResult:
        r"""Fit the model to an image from a bounding box of the face.

        As an AAM fitter, it starts from the reference shape (the model's
        landmarks seen from the front) aligned with the box. The box gives no
        landmarks to fit to, so the image term alone drives the fit: itwmm
        fits from landmarks, and a fit from landmarks found first (for
        instance, by an AAM fitted from the box) with :meth:`fit_from_shape`
        is the better fit.

        Parameters
        ----------
        image : `menpo.image.Image`
            The image.
        bounding_box : `menpo.shape.PointDirectedGraph`
            The face's bounding box.
        max_iters : `int`, optional
            The most iterations.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The image's true landmarks, for the result's landmark errors.
        return_costs : `bool`, optional
            Whether the result has the cost of each iteration's parameters,
            and its terms.
        focal_length : `float` or ``None``, optional
            The camera's focal length in the image's pixels, if known.
        optimise_focal_length : `bool` or ``None``, optional
            Whether to optimise the focal length. ``None`` optimises it unless
            ``focal_length`` is given.

        Returns
        -------
        result : :map:`MorphableModelFitterResult`
        """
        assert self.reference_shape is not None
        return self.fit_from_shape(
            image,
            align_shape_with_bounding_box(self.reference_shape, bounding_box),
            max_iters=max_iters,
            gt_shape=gt_shape,
            return_costs=return_costs,
            focal_length=focal_length,
            optimise_focal_length=optimise_focal_length,
            fit_landmarks=False,
        )

    def _fitter_result(
        self,
        image: Image,
        algorithm_results: Sequence[MorphableModelResult],
        affine_transforms: list[Affine],
        scale_transforms: Sequence[UniformScale | NonUniformScale],
        gt_shape: PointCloud | None = None,
    ) -> MorphableModelFitterResult:
        return MorphableModelFitterResult(
            results=algorithm_results,
            scales=self.scales,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            image=image,
            gt_shape=gt_shape,
        )


def frontal_landmarks(model: ColouredMorphableModel) -> PointCloud:
    r"""The model's mean landmarks seen from the front, (row, column): the reference shape for a bounding box.

    The model's frame has its y axis up, as the rows of an image go down.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`

    Returns
    -------
    landmarks : `menpo.shape.PointCloud`
    """
    points = model.shape_model.mean().points[model.model_landmarks_index]
    return PointCloud(points[:, [1, 0]] * [-1.0, 1.0])
