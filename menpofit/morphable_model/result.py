r"""The result of fitting a 3D Morphable Model to an image."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from menpo.shape import PointCloud

from menpofit.result import (
    MultiScaleParametricIterativeResult,
    ParametricIterativeResult,
)

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo.shape import TriMesh
    from menpo.transform import Affine, Homogeneous, NonUniformScale, UniformScale
    from menpo3d.camera import OrthographicCamera
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray


class _MorphableModelMeshes:
    # the meshes and cameras of a fit, from its shape parameters and cameras
    model: ColouredMorphableModel
    cameras: list[OrthographicCamera]
    shape_parameters: list[NDArray[Any]]

    def mesh(self, i: int = -1) -> TriMesh:
        r"""The shape at an iteration (the last by default), in the model's frame.

        Parameters
        ----------
        i : `int`, optional
            The iteration: 0 is the start.
        """
        return self.model.shape_model.instance(
            self.shape_parameters[i], normalized_weights=True
        )

    @property
    def meshes(self) -> list[TriMesh]:
        r"""The shape at the start and after each iteration."""
        return [self.mesh(i) for i in range(len(self.shape_parameters))]

    @property
    def final_mesh(self) -> TriMesh:
        return self.mesh(-1)

    @property
    def initial_mesh(self) -> TriMesh:
        return self.mesh(0)

    @property
    def final_camera(self) -> OrthographicCamera:
        return self.cameras[-1]

    @property
    def initial_camera(self) -> OrthographicCamera:
        return self.cameras[0]

    def mesh_in_image(self, i: int = -1) -> TriMesh:
        r"""The shape at an iteration projected into the image: (row, column, depth)."""
        return self.cameras[i].apply(self.mesh(i))


class MorphableModelResult(_MorphableModelMeshes, ParametricIterativeResult):
    r"""The iterations of a 3D Morphable Model fit.

    As the result of every menpofit fitter, its shapes are 2D: the model's
    landmarks projected into the image at each iteration, so the landmark
    errors and plots of menpofit's results apply. The meshes and cameras are
    kept as well.

    Each list of parameters has an entry for the start and one per iteration.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`
        The model fitted.
    shape_parameters : `list` of ``(n_shape,)`` `ndarray`
        The shape model's normalised weights.
    cameras : `list` of `menpo3d.camera.OrthographicCamera`
        The cameras.
    costs : `list` of `float` or ``None``
        The cost at each set of parameters, if the fit was asked for them. The texture is compared at points
        drawn anew at each iteration (unless every visible pixel is), so the
        costs of different iterations differ by the draw as well as by the
        parameters.
    cost_terms : `list` of `dict` of `str` to `float` or ``None``
        Each cost's parts (with the costs): ``"texture"``, ``"landmarks"``, ``"shape_prior"``
        (and ``"texture_prior"``).
    texture_parameters : `list` of ``(n_texture,)`` `ndarray` or ``None``, optional
        The texture model's normalised weights, for an algorithm that
        optimises them.
    diverged : `bool`, optional
        Whether the fit stopped because a step put the model behind the
        camera, or made it not finite; the result ends before that step.
    image : `menpo.image.Image` or ``None``, optional
        The image fitted.
    initial_shape : `menpo.shape.PointCloud` or ``None``, optional
        The landmarks the fit started from, (row, column).
    gt_shape : `menpo.shape.PointCloud` or ``None``, optional
        The image's true landmarks, for the landmark errors.
    """

    def __init__(
        self,
        model: ColouredMorphableModel,
        shape_parameters: Sequence[NDArray[Any]],
        cameras: Sequence[OrthographicCamera],
        costs: Sequence[float] | None,
        cost_terms: Sequence[dict[str, float]] | None,
        texture_parameters: Sequence[NDArray[Any]] | None = None,
        diverged: bool = False,
        image: Image | None = None,
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
    ) -> None:
        self.model = model
        self.cameras = list(cameras)
        self.cost_terms = None if cost_terms is None else list(cost_terms)
        self.texture_parameters = (
            None if texture_parameters is None else list(texture_parameters)
        )
        self.diverged = diverged
        landmarks = model.model_landmarks_index
        shapes = [
            PointCloud(
                camera.apply(
                    model.shape_model.instance(p, normalized_weights=True)
                ).points[landmarks][:, :2]
            )
            for p, camera in zip(shape_parameters, self.cameras)
        ]
        super().__init__(
            shapes=shapes,
            shape_parameters=shape_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=None if costs is None else list(costs),
        )


class MorphableModelFitterResult(
    _MorphableModelMeshes, MultiScaleParametricIterativeResult
):
    r"""The result of :map:`MorphableModelFitter`: a fit in the image it was given.

    As an AAM's result, its shapes (the projected model landmarks) are in the
    original image, mapped back from the rescaled feature image the model was
    fitted in. So are its cameras: a camera's focal length and principal point
    are mapped with the image, which projects every point exactly where the
    shapes are mapped to.

    Parameters
    ----------
    results : `list` of :map:`MorphableModelResult`
        The fit at each scale (a morphable model is fitted at one).
    scales : `list` of `float`
        The scales.
    affine_transforms : `list` of `menpo.transform.Affine`
        Per scale, the transform from the feature image's frame to the
        image's.
    scale_transforms : `list` of `menpo.transform.Scale`
        Per scale, the transform from the scale's image to the feature image.
    image : `menpo.image.Image` or ``None``, optional
        The image fitted.
    gt_shape : `menpo.shape.PointCloud` or ``None``, optional
        The image's true landmarks, for the landmark errors.
    """

    def __init__(
        self,
        results: Sequence[MorphableModelResult],
        scales: Sequence[float],
        affine_transforms: Sequence[Affine],
        scale_transforms: Sequence[UniformScale | NonUniformScale],
        image: Image | None = None,
        gt_shape: PointCloud | None = None,
    ) -> None:
        super().__init__(
            results=results,
            scales=scales,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            image=image,
            gt_shape=gt_shape,
        )
        self.model = results[0].model
        self.cameras = []
        self.texture_parameters: list[NDArray[Any]] | None = (
            None if results[0].texture_parameters is None else []
        )
        self.cost_terms: list[dict[str, float]] | None = (
            None if results[0].cost_terms is None else []
        )
        for r, affine, scale in zip(results, affine_transforms, scale_transforms):
            self.cameras += [
                camera_in_image(c, scale.compose_before(affine)) for c in r.cameras
            ]
            if self.texture_parameters is not None and r.texture_parameters is not None:
                self.texture_parameters += r.texture_parameters
            if self.cost_terms is not None and r.cost_terms is not None:
                self.cost_terms += r.cost_terms
        #: whether the fit stopped because a step put the model behind the camera
        self.diverged = results[-1].diverged


def camera_in_image(
    camera: OrthographicCamera, transform: Homogeneous
) -> OrthographicCamera:
    r"""The camera whose projections are a camera's mapped by a 2D transform.

    menpo3d's projections put the principal point at the centre of the image
    shape they are given, so a uniform scale and a translation of the image
    (as rescaling and most features make) map a camera exactly: its focal
    length is scaled, and its image shape is set so that its centre is the
    mapped principal point.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    transform : `menpo.transform.Homogeneous`
        A 2D transform of (row, column): a uniform scale and a translation.

    Returns
    -------
    camera : `menpo3d.camera.OrthographicCamera`
        A camera of the same type.

    Raises
    ------
    ValueError
        If the transform rotates, shears or scales the rows and columns
        differently.
    """
    h = transform.h_matrix
    s = h[0, 0]
    if not np.allclose([h[0, 1], h[1, 0], h[1, 1] - s], 0, atol=1e-9 * abs(s)):
        raise ValueError(
            "A camera maps exactly only by a uniform scale and a translation, "
            f"not by {h[:2, :2].tolist()}"
        )
    camera = camera.copy()
    projection = camera.projection_transform
    centre = np.array([projection.height, projection.width]) / 2.0
    height, width = 2 * (s * centre + h[:2, 2])
    projection.height, projection.width = float(height), float(width)
    if hasattr(projection, "focal_length"):
        projection.focal_length = projection.focal_length * s
    return camera
