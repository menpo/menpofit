r"""Fitting a 3D Morphable Model to an image from its landmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from menpo.shape import PointCloud
from menpo3d.camera import PerspectiveCamera

from menpofit.morphable_model.algorithm.lk import (
    MorphableModelLucasKanade,
    ProjectOutForwardAdditive,
)

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray

    from menpofit.morphable_model.result import MorphableModelResult


class MorphableModelFitter:
    r"""Fits a 3D Morphable Model to an image, starting from the image's landmarks.

    The camera is first estimated from the landmarks (a perspective camera,
    from the model's mean landmarks by PnP), then the shape, the camera and
    (for some algorithms) the texture are optimised together.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`
        The model.
    algorithm_cls : `type`, optional
        The algorithm: :map:`ProjectOutForwardAdditive` (the default) or
        :map:`SimultaneousForwardAdditive`.
    **algorithm_kwargs
        The algorithm's parameters (``n_samples``, the term weights, ``eps``,
        ``seed``...), as :map:`MorphableModelLucasKanade` takes them. Whether
        the focal length is optimised is given to :meth:`fit_from_shape`.
    """

    def __init__(
        self,
        model: ColouredMorphableModel,
        algorithm_cls: type[MorphableModelLucasKanade] = ProjectOutForwardAdditive,
        **algorithm_kwargs: Any,
    ) -> None:
        if "with_focal_length" in algorithm_kwargs:
            raise TypeError(
                "Whether the focal length is optimised is fit_from_shape's "
                "optimise_focal_length, not an argument of the fitter"
            )
        self.model = model
        self.algorithm_cls = algorithm_cls
        self.algorithm_kwargs = algorithm_kwargs
        # an algorithm per setting of the focal length, made when first needed
        self._algorithms: dict[bool, MorphableModelLucasKanade] = {}

    def algorithm(self, optimise_focal_length: bool) -> MorphableModelLucasKanade:
        r"""The algorithm, optimising the focal length or not."""
        if optimise_focal_length not in self._algorithms:
            self._algorithms[optimise_focal_length] = self.algorithm_cls(
                self.model,
                with_focal_length=optimise_focal_length,
                **self.algorithm_kwargs,
            )
        return self._algorithms[optimise_focal_length]

    def initial_camera(
        self,
        image_shape: tuple[int, int],
        landmarks: PointCloud,
        focal_length: float | None = None,
    ) -> PerspectiveCamera:
        r"""The camera that projects the model's mean landmarks onto the given ones.

        Parameters
        ----------
        image_shape : ``(height, width)``
            The image's shape.
        landmarks : `menpo.shape.PointCloud`
            The image's landmarks, (row, column), one per model landmark.
        focal_length : `float` or ``None``, optional
            The focal length, in pixels; ``None`` is the image's larger side.

        Returns
        -------
        camera : `menpo3d.camera.PerspectiveCamera`
        """
        if focal_length is None:
            focal_length = float(max(image_shape))
        mean = self.model.shape_model.mean().points[self.model.model_landmarks_index]
        return PerspectiveCamera.init_from_2d_projected_shape(
            PointCloud(mean), landmarks, image_shape, focal_length=focal_length
        )

    def fit_from_shape(
        self,
        image: Image,
        initial_shape: PointCloud,
        focal_length: float | None = None,
        optimise_focal_length: bool | None = None,
        max_iters: int = 20,
        initial_shape_parameters: NDArray[Any] | None = None,
        gt_shape: PointCloud | None = None,
    ) -> MorphableModelResult:
        r"""Fit the model to an image from its landmarks.

        Parameters
        ----------
        image : `menpo.image.Image`
            The image, with as many channels as the model's texture (and in
            the texture's units: features, if the texture is of features).
        initial_shape : `menpo.shape.PointCloud`
            The image's landmarks, (row, column), one per model landmark. They
            give the initial camera and are the landmark term's target.
        focal_length : `float` or ``None``, optional
            The camera's focal length in pixels, if known. ``None`` starts
            from the image's larger side.
        optimise_focal_length : `bool` or ``None``, optional
            Whether to optimise the focal length. ``None`` optimises it unless
            ``focal_length`` is given. In the known-answer tests, optimising it
            from the image's larger side recovered the true focal length to
            about 10%, and from a much larger start it ran away (the focal
            length and the depth then trade off almost freely).
        max_iters : `int`, optional
            The most iterations.
        initial_shape_parameters : ``(n_shape,)`` `ndarray` or ``None``, optional
            The shape model's normalised weights to start from; the mean shape
            if ``None``.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The image's true landmarks, for the result's landmark errors.

        Returns
        -------
        result : :map:`MorphableModelResult`
        """
        if optimise_focal_length is None:
            optimise_focal_length = focal_length is None
        camera = self.initial_camera(
            (image.shape[0], image.shape[1]), initial_shape, focal_length
        )
        return self.algorithm(optimise_focal_length).run(
            image,
            camera,
            initial_shape,
            initial_shape_parameters=initial_shape_parameters,
            max_iters=max_iters,
            gt_shape=gt_shape,
        )
