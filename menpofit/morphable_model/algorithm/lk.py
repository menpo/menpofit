r"""Lucas-Kanade (Gauss-Newton) algorithms that fit a 3D Morphable Model to an image.

Ported from itwmm (Booth et al., "3D Reconstruction of 'In-the-Wild' Faces in
Images and Videos", TPAMI 2018). The cost of a fit is

.. math::
    \frac{c_f}{N} \lVert t - I(W(p, c)) \rVert^2
    + c_l \lVert W_l(p, c) - s \rVert^2
    + \sum_j c_{p,j}\, p_j^2 \;\Big[ + c_t \lVert \lambda \rVert^2 \Big]

over the shape model's normalised weights :math:`p` and the camera :math:`c`:
the model's texture :math:`t` against the image :math:`I` at the projections
:math:`W` of points on the model's visible surface (:math:`N` is the number of
values compared, the channels times the samples, so :math:`c_f` does not depend
on the number of samples), the projected model landmarks :math:`W_l` against the
image's landmarks :math:`s`, and a prior on the weights. The project-out
algorithm removes the texture model's span from the texture term, the
simultaneous one optimises the texture's normalised weights :math:`\lambda`
too, with their own prior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.feature import gradient
from menpo.model import PCAModel

from menpofit.morphable_model.algorithm.sampling import (
    SurfaceSamples,
    shape_basis_at,
    texture_at,
    visible_samples,
)
from menpofit.morphable_model.algorithm.system import NormalEquations
from menpofit.morphable_model.algorithm.terms import (
    ProjectOut,
    data_term,
    landmark_term,
)
from menpofit.morphable_model.derivatives import n_camera_parameters, update_camera

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo.shape import PointCloud, TriMesh
    from menpo3d.camera import OrthographicCamera
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray


@dataclass
class MorphableModelAlgorithmResult:
    r"""The iterations of a 3D Morphable Model fit.

    Each list has an entry for the start and one per iteration.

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
        drawn anew at each iteration, so costs of different iterations differ
        by the draw as well as by the parameters.
    texture_parameters : `list` of ``(n_texture,)`` `ndarray` or ``None``
        The texture model's normalised weights, for an algorithm that
        optimises them.
    """

    model: ColouredMorphableModel
    shape_parameters: list[NDArray[Any]]
    cameras: list[OrthographicCamera]
    costs: list[float]
    texture_parameters: list[NDArray[Any]] | None = None
    #: the parts of each cost: ``"texture"``, ``"landmarks"``, ``"shape_prior"`` (and ``"texture_prior"``)
    cost_terms: list[dict[str, float]] = field(default_factory=list)

    @property
    def n_iters(self) -> int:
        return len(self.shape_parameters) - 1

    def mesh(self, i: int = -1) -> TriMesh:
        r"""The shape at an iteration (the last by default), in the model's frame."""
        return self.model.shape_model.instance(
            self.shape_parameters[i], normalized_weights=True
        )

    @property
    def final_mesh(self) -> TriMesh:
        return self.mesh(-1)

    @property
    def initial_mesh(self) -> TriMesh:
        return self.mesh(0)

    def projected_landmarks(self, i: int = -1) -> NDArray[Any]:
        r"""The model's landmarks projected into the image at an iteration, (row, column)."""
        points = self.mesh(i).points[self.model.model_landmarks_index]
        return self.cameras[i].apply(points)[:, :2]


class MorphableModelLucasKanade:
    r"""Base class of the Gauss-Newton algorithms that fit a 3D Morphable Model.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`
        The model: a shape model of meshes, a texture model of per-vertex
        colours or features with as many channels as the images it fits, and
        the vertices of its landmarks.
    n_samples : `int` or ``None``, optional
        The number of visible points at which the texture is compared at each
        iteration, drawn anew each time; ``None`` compares every visible pixel.
    data_weight : `float`, optional
        :math:`c_f`, the weight of the texture term (whose squared error is
        divided by the number of values compared). The texture term is a mean
        squared error, so its scale is that of the texture: the default, 3, is
        itwmm's, for its feature images. With colours in ``[0, 1]`` the term
        is a few thousandths and the landmarks and priors decide the fit unless
        this weight is much larger.
    landmarks_weight : `float`, optional
        :math:`c_l`, the weight of the landmark term (squared pixels).
    shape_prior_weight : `float` or ``(n_shape,)`` `ndarray`, optional
        :math:`c_p`, the weight of the prior on the shape model's normalised
        weights, or one per component (for instance, identity and expression
        components weighted differently).
    with_focal_length : `bool`, optional
        Whether the camera's focal length is optimised.
    eps : `float`, optional
        The fit stops when the projected landmarks move less than this, in
        pixels on average, in an iteration.
    seed : `int` or ``None``, optional
        The seed of the random draw of the points compared.
    """

    def __init__(
        self,
        model: ColouredMorphableModel,
        n_samples: int | None = 1000,
        data_weight: float = 3.0,
        landmarks_weight: float = 1.0,
        shape_prior_weight: float | NDArray[Any] = 1.0,
        with_focal_length: bool = False,
        eps: float = 1e-3,
        seed: int | None = 0,
    ) -> None:
        if not isinstance(model.shape_model, PCAModel):
            raise TypeError(
                "The model's shape model must be a menpo PCAModel, not "
                f"{type(model.shape_model).__name__}"
            )
        self.model = model
        #: the model's shape model
        self.shape_model: PCAModel[Any] = model.shape_model
        self.n_samples = n_samples
        self.data_weight = data_weight
        self.landmarks_weight = landmarks_weight
        self.shape_prior_weight = shape_prior_weight
        self.with_focal_length = with_focal_length
        self.eps = eps
        self.seed = seed
        self.landmark_samples = SurfaceSamples.at_vertices(
            np.asarray(model.model_landmarks_index)
        )
        self.landmark_basis = shape_basis_at(self.shape_model, self.landmark_samples)

    @property
    def n_shape(self) -> int:
        return self.shape_model.n_components

    def _texture_parameters(self) -> NDArray[Any] | None:
        return None

    def _add_texture(
        self,
        system: NormalEquations,
        residual: NDArray[Any],
        jacobians: dict[str, NDArray[Any]],
        texture_basis: NDArray[Any],
        texture: NDArray[Any] | None,
    ) -> float:
        raise NotImplementedError

    def _blocks(self, camera: OrthographicCamera) -> dict[str, int]:
        return {
            "shape": self.n_shape,
            "camera": n_camera_parameters(camera, self.with_focal_length),
        }

    def _system(
        self,
        image: Image,
        image_gradient: Image,
        landmarks: NDArray[Any] | None,
        shape: NDArray[Any],
        camera: OrthographicCamera,
        texture: NDArray[Any] | None,
        rng: np.random.Generator,
    ) -> tuple[NormalEquations, dict[str, float]]:
        # the system linearised at the current parameters, and its cost by term
        system = NormalEquations(self._blocks(camera))
        terms: dict[str, float] = {}
        instance = self.shape_model.instance(shape, normalized_weights=True)
        in_view = camera.view_transform.apply(instance.points)
        samples = visible_samples(
            camera.apply(instance), image.shape, self.n_samples, rng
        )
        if samples.n_samples > 0:
            t_mean, t_basis = texture_at(
                self.model.texture_model, samples, self.model.n_channels
            )
            r, J = data_term(
                camera,
                samples.interpolate(in_view),
                shape_basis_at(self.shape_model, samples),
                t_mean,
                image,
                image_gradient,
                self.with_focal_length,
            )
            terms["texture"] = self._add_texture(system, r, J, t_basis, texture)
        if landmarks is not None and self.landmarks_weight > 0:
            before = system.cost
            system.add(
                self.landmarks_weight,
                *landmark_term(
                    camera,
                    self.landmark_samples.interpolate(in_view),
                    self.landmark_basis,
                    landmarks,
                    self.with_focal_length,
                ),
            )
            terms["landmarks"] = system.cost - before
        before = system.cost
        system.add_prior(self.shape_prior_weight, "shape", shape)
        terms["shape_prior"] = system.cost - before
        if texture is not None:
            before = system.cost
            self._add_texture_prior(system, texture)
            terms["texture_prior"] = system.cost - before
        return system, terms

    def _add_texture_prior(
        self, system: NormalEquations, texture: NDArray[Any]
    ) -> None:
        raise NotImplementedError

    def run(
        self,
        image: Image,
        initial_camera: OrthographicCamera,
        landmarks: PointCloud | None = None,
        initial_shape: NDArray[Any] | None = None,
        max_iters: int = 10,
    ) -> MorphableModelAlgorithmResult:
        r"""Fit the model to an image.

        Parameters
        ----------
        image : `menpo.image.Image`
            The image, with as many channels as the texture model.
        initial_camera : `menpo3d.camera.OrthographicCamera`
            The camera to start from (for example, estimated from the
            landmarks).
        landmarks : `menpo.shape.PointCloud` or ``None``, optional
            The image's landmarks, (row, column), one per model landmark; if
            ``None``, the landmark term is left out.
        initial_shape : ``(n_shape,)`` `ndarray` or ``None``, optional
            The shape model's normalised weights to start from; the mean shape
            if ``None``.
        max_iters : `int`, optional
            The most iterations.

        Returns
        -------
        result : :class:`MorphableModelAlgorithmResult`
        """
        if image.n_channels != self.model.n_channels:
            raise ValueError(
                f"The model's texture has {self.model.n_channels} channels, the image {image.n_channels}"
            )
        target = None if landmarks is None else landmarks.points
        rng = np.random.default_rng(self.seed)
        image_gradient = gradient(image)
        shape = (
            np.zeros(self.n_shape)
            if initial_shape is None
            else np.array(initial_shape, dtype=float)
        )
        camera = initial_camera
        texture = self._texture_parameters()
        shapes, cameras = [shape], [camera]
        textures = None if texture is None else [texture]
        costs: list[float] = []
        cost_terms: list[dict[str, float]] = []
        for k in range(max_iters + 1):
            system, terms = self._system(
                image, image_gradient, target, shape, camera, texture, rng
            )
            costs.append(system.cost)
            cost_terms.append(terms)
            if k == max_iters:
                break
            step = system.solve()
            before = self._projected_landmarks(shape, camera)
            shape = shape + step["shape"]
            camera = update_camera(camera, step["camera"], self.with_focal_length)
            shapes.append(shape)
            cameras.append(camera)
            if texture is not None and textures is not None:
                texture = texture + step["texture"]
                textures.append(texture)
            moved = np.linalg.norm(
                self._projected_landmarks(shape, camera) - before, axis=1
            ).mean()
            if moved < self.eps:
                system, terms = self._system(
                    image, image_gradient, target, shape, camera, texture, rng
                )
                costs.append(system.cost)
                cost_terms.append(terms)
                break
        return MorphableModelAlgorithmResult(
            model=self.model,
            shape_parameters=shapes,
            cameras=cameras,
            costs=costs,
            texture_parameters=textures,
            cost_terms=cost_terms,
        )

    def _projected_landmarks(
        self, shape: NDArray[Any], camera: OrthographicCamera
    ) -> NDArray[Any]:
        points = self.shape_model.mean().points[self.model.model_landmarks_index]
        points = points + np.einsum("ndp,p->nd", self.landmark_basis, shape)
        return camera.apply(points)[:, :2]


class ProjectOutForwardAdditive(MorphableModelLucasKanade):
    r"""Project-out Gauss-Newton: the texture model's span is projected out of the texture term.

    The texture term compares the image with the mean texture in the
    orthogonal complement of the texture model's span (at the points
    compared), so the texture's weights need not be optimised. As itwmm's
    image fitting.
    """

    def _add_texture(
        self,
        system: NormalEquations,
        residual: NDArray[Any],
        jacobians: dict[str, NDArray[Any]],
        texture_basis: NDArray[Any],
        texture: NDArray[Any] | None,
    ) -> float:
        P = ProjectOut(texture_basis)
        before = system.cost
        system.add(
            self.data_weight / len(residual),
            P(residual),
            {name: P(J) for name, J in jacobians.items()},
        )
        return system.cost - before


class SimultaneousForwardAdditive(MorphableModelLucasKanade):
    r"""Simultaneous Gauss-Newton: the texture's weights are optimised with the shape and the camera.

    Parameters
    ----------
    model : `menpo3d.morphablemodel.ColouredMorphableModel`
        The model.
    texture_prior_weight : `float`, optional
        :math:`c_t`, the weight of the prior on the texture model's
        normalised weights. Against the texture term, a mean, a weight of 1
        holds the texture near the mean unless ``data_weight`` is large.
    **kwargs
        As :class:`MorphableModelLucasKanade`.
    """

    def __init__(
        self,
        model: ColouredMorphableModel,
        texture_prior_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.texture_prior_weight = texture_prior_weight

    def _blocks(self, camera: OrthographicCamera) -> dict[str, int]:
        return {
            **super()._blocks(camera),
            "texture": self.model.texture_model.n_components,
        }

    def _texture_parameters(self) -> NDArray[Any] | None:
        return np.zeros(self.model.texture_model.n_components)

    def _add_texture_prior(
        self, system: NormalEquations, texture: NDArray[Any]
    ) -> None:
        system.add_prior(self.texture_prior_weight, "texture", texture)

    def _add_texture(
        self,
        system: NormalEquations,
        residual: NDArray[Any],
        jacobians: dict[str, NDArray[Any]],
        texture_basis: NDArray[Any],
        texture: NDArray[Any] | None,
    ) -> float:
        assert texture is not None
        before = system.cost
        # the texture is the mean plus the basis times the weights: r = t(lambda) - I(W)
        system.add(
            self.data_weight / len(residual),
            residual + texture_basis @ texture,
            {**jacobians, "texture": texture_basis},
        )
        return system.cost - before
