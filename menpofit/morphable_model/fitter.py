r"""Fitting a 3D Morphable Model to an image from its landmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from menpo.shape import PointCloud
from menpo3d.camera import PerspectiveCamera

from menpofit.morphable_model.result import MorphableModelResult
from menpofit.morphable_model.algorithm.lk import (
    MorphableModelLucasKanade,
    ProjectOutForwardAdditive,
)

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo3d.camera import OrthographicCamera
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray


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
        shape_parameters: NDArray[Any] | None = None,
    ) -> PerspectiveCamera:
        r"""The camera that projects the model's landmarks onto the given ones.

        Parameters
        ----------
        image_shape : ``(height, width)``
            The image's shape.
        landmarks : `menpo.shape.PointCloud`
            The image's landmarks, (row, column), one per model landmark.
        focal_length : `float` or ``None``, optional
            The focal length, in pixels; ``None`` is the image's larger side.
        shape_parameters : ``(n_shape,)`` `ndarray` or ``None``, optional
            The shape model's normalised weights of the shape whose landmarks
            are projected; the mean shape if ``None``.

        Returns
        -------
        camera : `menpo3d.camera.PerspectiveCamera`
        """
        if focal_length is None:
            focal_length = float(max(image_shape))
        shape = (
            self.model.shape_model.mean()
            if shape_parameters is None
            else self.model.shape_model.instance(
                shape_parameters, normalized_weights=True
            )
        )
        points = shape.points[self.model.model_landmarks_index]
        return PerspectiveCamera.init_from_2d_projected_shape(
            PointCloud(points), landmarks, image_shape, focal_length=focal_length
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
        # the image at the model's scale (the landmarks' diagonal) and in its features
        scale = 1.0
        fitted_image = image
        landmarks = initial_shape
        if self.model.diagonal is not None:
            fitted_image = image.copy()
            fitted_image.landmarks["__initial_shape"] = initial_shape
            fitted_image, transform = fitted_image.rescale_landmarks_to_diagonal_range(
                self.model.diagonal, group="__initial_shape", return_transform=True
            )
            # the transform maps the rescaled image's points to the original's
            scale = 1.0 / float(transform.h_matrix[0, 0])
            landmarks = fitted_image.landmarks["__initial_shape"]
            if focal_length is not None:
                focal_length = focal_length * scale
        fitted_image = self.model.holistic_features(fitted_image)
        camera = self.initial_camera(
            (fitted_image.shape[0], fitted_image.shape[1]),
            landmarks,
            focal_length,
            shape_parameters=initial_shape_parameters,
        )
        result = self.algorithm(optimise_focal_length).run(
            fitted_image,
            camera,
            landmarks,
            initial_shape_parameters=initial_shape_parameters,
            max_iters=max_iters,
        )
        # the cameras of the original image: a projection is linear in its focal length and principal point, so
        # dividing both by the scale maps the rescaled image's points to the original's exactly
        return MorphableModelResult(
            model=result.model,
            shape_parameters=result.shape_parameters,
            cameras=[_rescaled_camera(c, 1.0 / scale) for c in result.cameras],
            costs=result.costs,
            cost_terms=result.cost_terms,
            texture_parameters=result.texture_parameters,
            diverged=result.diverged,
            image=image,
            initial_shape=initial_shape,
            gt_shape=gt_shape,
        )


def _rescaled_camera(camera: OrthographicCamera, factor: float) -> OrthographicCamera:
    # the camera that projects into an image `factor` times larger: its focal length and principal point scaled
    camera = camera.copy()
    projection = camera.projection_transform
    projection.focal_length = projection.focal_length * factor
    projection.principal_point = projection.principal_point * factor
    projection.height = projection.height * factor
    projection.width = projection.width * factor
    return camera
