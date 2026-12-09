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

from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.feature import gradient
from menpo.model import PCAModel
from menpo.shape import PointCloud
from menpo3d.camera import PerspectiveCamera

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
from menpofit.morphable_model.result import MorphableModelResult

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo3d.camera import OrthographicCamera
    from menpo3d.morphablemodel import ColouredMorphableModel
    from numpy.typing import NDArray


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

    def _blocks(
        self, camera: OrthographicCamera, with_focal_length: bool
    ) -> dict[str, int]:
        return {
            "shape": self.n_shape,
            "camera": n_camera_parameters(camera, with_focal_length),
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
        with_focal_length: bool,
    ) -> tuple[NormalEquations, dict[str, float]]:
        # the system linearised at the current parameters, and its cost by term
        system = NormalEquations(self._blocks(camera, with_focal_length))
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
                with_focal_length,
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
                    with_focal_length,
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

    def initial_camera(
        self,
        image_shape: tuple[int, int],
        landmarks: PointCloud,
        focal_length: float | None = None,
        shape_parameters: NDArray[Any] | None = None,
    ) -> PerspectiveCamera:
        r"""The camera that projects the model's landmarks onto the given ones (by PnP).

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
            self.shape_model.mean()
            if shape_parameters is None
            else self.shape_model.instance(shape_parameters, normalized_weights=True)
        )
        points = shape.points[self.model.model_landmarks_index]
        return PerspectiveCamera.init_from_2d_projected_shape(
            PointCloud(points), landmarks, image_shape, focal_length=focal_length
        )

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        initial_camera: OrthographicCamera | None = None,
        focal_length: float | None = None,
        optimise_focal_length: bool | None = None,
        initial_shape_parameters: NDArray[Any] | None = None,
        fit_landmarks: bool = True,
    ) -> MorphableModelResult:
        r"""Fit the model to an image, from the image's landmarks.

        The landmarks give the initial camera (by PnP, unless
        ``initial_camera`` is given) and are the landmark term's target. The
        fit stops after ``max_iters`` iterations, when the projected landmarks
        move less than ``eps`` in an iteration, or when a step would put a
        vertex behind a perspective camera or make the model not finite (the
        result is then marked ``diverged`` and ends before that step).

        Parameters
        ----------
        image : `menpo.image.Image`
            The image, with as many channels as the texture model (in its
            features, at the model's scale).
        initial_shape : `menpo.shape.PointCloud`
            The image's landmarks, (row, column), one per model landmark.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The image's true landmarks, for the result's landmark errors.
        max_iters : `int`, optional
            The most iterations.
        return_costs : `bool`, optional
            Whether the result has the cost of each iteration's parameters,
            and its terms. They come with each step, but the cost of the last
            parameters takes one more evaluation.
        initial_camera : `menpo3d.camera.OrthographicCamera` or ``None``, optional
            The camera to start from; ``None`` estimates it from the landmarks
            (:meth:`initial_camera`).
        focal_length : `float` or ``None``, optional
            The focal length of the estimated initial camera, in pixels, if
            known; ``None`` starts from the image's larger side.
        optimise_focal_length : `bool` or ``None``, optional
            Whether to optimise the focal length. ``None`` optimises it if the
            camera is estimated without a known focal length. In the
            known-answer tests, optimising it from the image's larger side
            recovered the true focal length to about 10%, and from a much
            larger start it ran away (the focal length and the depth then
            trade off almost freely).
        initial_shape_parameters : ``(n_shape,)`` `ndarray` or ``None``, optional
            The shape model's normalised weights to start from; the mean shape
            if ``None``.
        fit_landmarks : `bool`, optional
            Whether the landmarks are the landmark term's target; if not, they
            only give the initial camera (as an initial shape estimated from a
            bounding box does) and the landmark term is left out.

        Returns
        -------
        result : :map:`MorphableModelResult`
        """
        if image.n_channels != self.model.n_channels:
            raise ValueError(
                f"The model's texture has {self.model.n_channels} channels, the image {image.n_channels}"
            )
        if initial_camera is not None and focal_length is not None:
            raise ValueError(
                "focal_length is that of the estimated camera: give one or the other"
            )
        if optimise_focal_length is None:
            optimise_focal_length = initial_camera is None and focal_length is None
        shape = (
            np.zeros(self.n_shape)
            if initial_shape_parameters is None
            else np.array(initial_shape_parameters, dtype=float)
        )
        camera = (
            self.initial_camera(
                (image.shape[0], image.shape[1]), initial_shape, focal_length, shape
            )
            if initial_camera is None
            else initial_camera
        )
        target = initial_shape.points if fit_landmarks else None
        rng = np.random.default_rng(self.seed)
        image_gradient = gradient(image)
        texture = self._texture_parameters()
        shapes, cameras = [shape], [camera]
        textures = None if texture is None else [texture]
        costs: list[float] = []
        cost_terms: list[dict[str, float]] = []
        diverged = False
        for _ in range(max_iters):
            system, terms = self._system(
                image,
                image_gradient,
                target,
                shape,
                camera,
                texture,
                rng,
                optimise_focal_length,
            )
            costs.append(system.cost)
            cost_terms.append(terms)
            step = system.solve()
            new_shape = shape + step["shape"]
            new_camera = update_camera(camera, step["camera"], optimise_focal_length)
            if not self._in_front_of_the_camera(new_shape, new_camera):
                diverged = True
                break
            moved = np.linalg.norm(
                self._projected_landmarks(new_shape, new_camera)
                - self._projected_landmarks(shape, camera),
                axis=1,
            ).mean()
            shape, camera = new_shape, new_camera
            shapes.append(shape)
            cameras.append(camera)
            if texture is not None and textures is not None:
                texture = texture + step["texture"]
                textures.append(texture)
            if moved < self.eps:
                break
        if return_costs and not diverged:
            # the cost of the parameters the fit ends with
            system, terms = self._system(
                image,
                image_gradient,
                target,
                shape,
                camera,
                texture,
                rng,
                optimise_focal_length,
            )
            costs.append(system.cost)
            cost_terms.append(terms)
        return MorphableModelResult(
            model=self.model,
            shape_parameters=shapes,
            cameras=cameras,
            costs=costs if return_costs else None,
            cost_terms=cost_terms if return_costs else None,
            texture_parameters=textures,
            diverged=diverged,
            image=image,
            initial_shape=initial_shape,
            gt_shape=gt_shape,
        )

    def _in_front_of_the_camera(
        self, shape: NDArray[Any], camera: OrthographicCamera
    ) -> bool:
        # every vertex finite, and in front of a perspective camera
        points = camera.view_transform.apply(
            self.shape_model.instance(shape, normalized_weights=True).points
        )
        if not np.isfinite(points).all():
            return False
        return not isinstance(camera, PerspectiveCamera) or bool(
            (points[:, 2] > 0).all()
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

    def _blocks(
        self, camera: OrthographicCamera, with_focal_length: bool
    ) -> dict[str, int]:
        return {
            **super()._blocks(camera, with_focal_length),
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
