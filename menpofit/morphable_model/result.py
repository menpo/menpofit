r"""The result of fitting a 3D Morphable Model to an image."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from menpo.shape import PointCloud

from menpofit.result import ParametricIterativeResult

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo.shape import TriMesh
    from menpo3d.camera import OrthographicCamera
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray


class MorphableModelResult(ParametricIterativeResult):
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
    costs : `list` of `float`
        The cost at each set of parameters. The texture is compared at points
        drawn anew at each iteration (unless every visible pixel is), so the
        costs of different iterations differ by the draw as well as by the
        parameters.
    cost_terms : `list` of `dict` of `str` to `float`
        Each cost's parts: ``"texture"``, ``"landmarks"``, ``"shape_prior"``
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
        costs: Sequence[float],
        cost_terms: Sequence[dict[str, float]],
        texture_parameters: Sequence[NDArray[Any]] | None = None,
        diverged: bool = False,
        image: Image | None = None,
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
    ) -> None:
        self.model = model
        self.cameras = list(cameras)
        self.cost_terms = list(cost_terms)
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
            costs=costs,
        )

    @property
    def costs(self) -> list[float]:
        r"""The cost at the start and after each iteration (a fit always has them).

        :type: `list` of `float`
        """
        assert self._costs is not None
        return self._costs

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
