from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from menpo.base import Targetable, Vectorizable
from menpo.shape import PointCloud
from menpo.transform.base import Transform, VComposable, VInvertible

from menpofit.checks import check_model
from menpofit.modelinstance import PDM, GlobalPDM, OrthoPDM
from menpofit.differentiable import DP

if TYPE_CHECKING:
    from menpo.model.pca import PCAModel
    from collections.abc import Callable
    from typing import Self
    from numpy.typing import NDArray
    from menpofit.differentiable import AlignmentWarp


# TODO: Should MDT implement VComposable and VInvertible?
class ModelDrivenTransform(
    Transform, Targetable, Vectorizable, VComposable, VInvertible, DP
):
    r"""
    A transform that couples a traditional landmark-based transform to a
    statistical linear model such that source points of the alignment transform
    are the points of the model. The weights of the transform are just the
    weights of statistical model.

    If no source is provided, the mean of the model is defined as the
    source landmarks of the transform.

    Parameters
    ----------
    model : :map:`PDM` or `subclass`
        A linear statistical shape model (Point Distribution Model).
    transform_cls : `subclass` of `menpo.transform.Alignment`
        A class of `menpo.transform.Alignment`. The align constructor will be
        called on this with the source and target landmarks. The target is set
        to the points generated from the model using the provide weights - the
        source is either given or set to the model's mean.
    source : `menpo.shape.PointCloud` or ``None``, optional
        The source landmarks of the transform. If ``None``, the mean of the
        model is used.
    """

    def __init__(
        self,
        model: OrthoPDM,
        transform_cls: Callable[[PointCloud, PointCloud], AlignmentWarp],
        source: PointCloud | None = None,
    ) -> None:
        # Check the provided model
        check_model(model, PDM)
        # Assign attributes
        self.pdm = model
        self._cached_points: NDArray[Any] | None = None
        self.dW_dl: NDArray[Any] | None = None
        if source is None:
            source = model.model.mean()
        self.transform: AlignmentWarp = transform_cls(source, self.target)

    @property
    def n_dims(self) -> int:
        r"""
        The number of dimensions that the transform supports.

        :type: `int`
        """
        return self.pdm.n_dims

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        r"""
        Apply this transform to the given object. Uses the internal transform.

        Parameters
        ----------
        x : ``(N, D)`` `ndarray` or a transformable object
            The object to be transformed.
        kwargs : `dict`
            Passed through to transforms `apply_inplace` method.

        Returns
        --------
        transformed : ``(N, D)`` `ndarray` or object
            The transformed object
        """
        return self.transform._apply(x, **kwargs)

    @property
    def target(self) -> PointCloud:
        r"""
        The current `menpo.shape.PointCloud` that this object produces.

        :type: `menpo.shape.PointCloud`
        """
        return self.pdm.target

    def _target_setter(self, new_target: PointCloud) -> None:
        self.pdm.set_target(new_target)

    def _new_target_from_state(self) -> PointCloud:
        # We delegate to PDM to handle all our Targetable duties. As a
        # result, *we* never need to call _sync_target_for_state, so we have
        # no need for an implementation of this method. Of course the
        # interface demands it, so the stub is here. Contrast with
        # _target_setter, which is required, because we will have to handle
        # external calls to set_target().
        raise NotImplementedError()

    def _sync_state_from_target(self) -> None:
        # Let the pdm update its state
        self.pdm._sync_state_from_target()
        # and update our transform to the new state
        self.transform.set_target(self.target)

    @property
    def n_parameters(self) -> int:
        r"""
        The total number of parameters.

        :type: `int`
        """
        return self.pdm.n_parameters

    def _as_vector(self) -> NDArray[Any]:
        r"""
        Return the current weights of this transform - this is the
        just the linear model's weights

        Returns
        -------
        params : ``(n_parameters,)`` `ndarray`
            The vector of weights
        """
        return self.pdm.as_vector()

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        self.pdm._from_vector_inplace(vector)
        # By here the pdm has updated our target state, we just need to
        # update the transform
        self.transform.set_target(self.target)

    def compose_after_from_vector_inplace(self, vector: NDArray[Any]) -> None:
        r"""
        Composes this warp with the warp of the parameters given, to first
        order: :math:`W(x; p) \leftarrow W(W_0(x; \Delta p); p)`, where
        :math:`W_0(x; \Delta p)` is the warp of :math:`\Delta p` about the rest
        shape (the model's mean), where the fitting algorithms linearise it.

        The vertices of the warp's source move by the increment
        :math:`\frac{\partial s}{\partial p}\Delta p` (the Jacobian of the
        shape model at rest) and are mapped through this warp, to first order
        with its spatial Jacobian (for a piecewise affine warp, at a vertex,
        the mean of its triangles' affine maps, as in [#matthews]_). The new parameters
        are those of the shape model for the moved vertices. To compose with the
        inverse of an increment, pass its negation.

        Parameters
        ----------
        vector : ``(N,)`` `ndarray`
            The increment, a vectorized `ModelDrivenTransform` to be applied
            **before** self.

        References
        ----------
        .. [#matthews] I. Matthews and S. Baker, "Active Appearance Models Revisited",
            International Journal of Computer Vision, 60(2):135-164, 2004.
        """
        source = self.transform.source.points
        # (n_points, n_dims): the increment's displacement of the source's vertices
        displacement = np.einsum("ipk, p -> ik", self._rest_d_dp(), vector)
        # (n_points, n_dims, n_dims): this warp's spatial Jacobian at its source's vertices
        dW_dx = self.transform.d_dx(source)
        moved = self.target.points + np.einsum("ijk, ik -> ij", dW_dx, displacement)
        # the shape model fits itself to the moved vertices (once: set_target would fit it twice)
        self.pdm.set_target(PointCloud(moved))
        self.transform.set_target(self.target)

    @property
    def has_true_inverse(self) -> bool:
        r"""
        Whether the transform has true inverse.

        :type: `bool`
        """
        return False

    def _build_pseudoinverse(self) -> ModelDrivenTransform:
        return self.from_vector(-self.as_vector())

    def pseudoinverse_vector(self, vector: NDArray[Any]) -> NDArray[Any]:
        r"""
        The vectorized pseudoinverse of a provided vector instance. Syntactic
        sugar for `self.from_vector(vector).pseudoinverse.as_vector()`.
        On `ModelDrivenTransform` this is especially fast - we just negate the
        vector provided.

        Parameters
        ----------
        vector : ``(P,)`` `ndarray`
            A vectorized version of self

        Returns
        -------
        pseudoinverse_vector : ``(N,)`` `ndarray`
            The pseudoinverse of the vector provided
        """
        return -vector

    def d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        r"""
        The derivative of this `ModelDrivenTransform` with respect to the
        parametrisation changes evaluated at points.

        This is done by chaining the derivative of points wrt the
        source landmarks on the transform (dW/dL) together with the Jacobian
        of the linear model wrt its weights (dX/dp).

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dp : ``(n_points, n_parameters, n_dims)`` `ndarray`
            The Jacobian with respect to the parametrisation.
        """
        # the points are optional only for the benefit of ParametricWarp
        assert points is not None, "d_dp of a ModelDrivenTransform needs points"
        # check if re-computation of dW/dl can be avoided
        if self._cached_points is None or not np.array_equal(
            self._cached_points, points
        ):
            # recompute dW/dl, the derivative each point wrt
            # the source landmarks
            self.dW_dl = self.transform.d_dl(points)
            # cache points
            self._cached_points = points

        # dX/dp is simply the Jacobian of the PDM
        dX_dp = self.pdm.d_dp(points)

        # PREVIOUS
        # dW_dX:  n_points x n_centres x n_dims
        # dX_dp:  n_centres x n_params x n_dims

        # dW_dl:  n_points x (n_dims) x n_centres x n_dims
        # dX_dp:  (n_points x n_dims) x n_params

        # The following is equivalent to
        # np.einsum('ild, lpd -> ipd', self.dW_dl, dX_dp)
        assert self.dW_dl is not None  # set above whenever the points changed
        dW_dp = np.tensordot(self.dW_dl, dX_dp, (1, 0))
        dW_dp = dW_dp.diagonal(axis1=3, axis2=1)

        # dW_dp:  n_points x n_params x n_dims

        return dW_dp

    def _rest_d_dp(self) -> NDArray[Any]:
        # the Jacobian of the shape model at rest (its target the model's mean), where the fitting algorithms
        # linearise the warp: (n_points, n_params, n_dims). It depends only on the model, so it is computed once.
        cached = getattr(self, "_rest_jacobian", None)
        if cached is None:
            rest = self.pdm.copy()
            rest.set_target(self.pdm.model.mean())
            cached = rest.d_dp(None)
            self._rest_jacobian = cached
        return cached

    def Jp(self) -> NDArray[Any]:
        r"""
        The parameters' Jacobian of the composition: the first order change in
        this transform's parameters per unit of the increment composed with it
        by :meth:`compose_after_from_vector_inplace`, at its current
        parameters (the least squares fit of the shape model's Jacobian to the
        moved vertices, as in [#papandreou]_).

        Returns
        -------
        Jp : ``(n_params, n_params)`` `ndarray`
            The parameters' Jacobian.

        References
        ----------
        .. [#papandreou] G. Papandreou and P. Maragos, "Adaptive and Constrained
            Algorithms for Inverse Compositional Active Appearance Model
            Fitting", Proceedings of IEEE Conference on Computer Vision and
            Pattern Recognition (CVPR), 2008.
        """
        source = self.transform.source.points
        # (n_points, n_params, n_dims): the moved vertices per unit of each increment parameter
        moved = np.einsum(
            "ijk, ipk -> ipj", self.transform.d_dx(source), self._rest_d_dp()
        )
        # (n_points, n_params, n_dims): the shape model's Jacobian at the current parameters
        dX_dp = self.pdm.d_dp(None)
        n_params = dX_dp.shape[1]
        A = dX_dp.transpose(0, 2, 1).reshape(-1, n_params)
        B = moved.transpose(0, 2, 1).reshape(-1, n_params)
        return np.linalg.lstsq(A, B, rcond=None)[0]


# noinspection PyMissingConstructor
class GlobalMDTransform(ModelDrivenTransform):
    r"""
    A transform that couples an alignment transform to a statistical model
    together with a global similarity transform, such that the weights of the
    transform are fully specified by both the weights of statistical model and
    the weights of the similarity transform. The model is assumed to generate an
    instance which is then transformed by the similarity transform; the result
    defines the target landmarks of the transform. If no source is provided,
    the mean of the model is defined as the source landmarks of the transform.

    Parameters
    ----------
    model : :map:`GlobalPDM` or `subclass`
        A linear statistical shape model (Point Distribution Model) that also
        has a global similarity transform.
    transform_cls : `subclass` of `menpo.transform.Alignment`
        A class of `menpo.transform.Alignment`. The align constructor will be
        called on this with the source and target landmarks. The target is set
        to the points generated from the model using the provide weights - the
        source is either given or set to the model's mean.
    source : `menpo.shape.PointCloud` or ``None``, optional
        The source landmarks of the transform. If ``None``, the mean of the
        model is used.
    """

    def __init__(
        self,
        model: OrthoPDM,
        transform_cls: Callable[[PointCloud, PointCloud], AlignmentWarp],
        source: PointCloud | None = None,
    ) -> None:
        # Check the provided model
        check_model(model, GlobalPDM)
        # Assign attributes
        super(GlobalMDTransform, self).__init__(model, transform_cls, source=source)


class OrthoMDTransform(GlobalMDTransform):
    r"""
    A transform that couples an alignment transform to a statistical model
    together with a global similarity transform, such that the weights of the
    transform are fully specified by both the weights of statistical model and
    the weights of the similarity transform. The model is assumed to generate an
    instance which is then transformed by the similarity transform; the result
    defines the target landmarks of the transform. If no source is provided, the
    mean of the model is defined as the source landmarks of the transform.

    This transform (in contrast to the :map:`GlobalMDTransform`)
    additionally orthonormalises both the global and the model basis against
    each other, ensuring that orthogonality and normalization is enforced
    across the unified bases.

    Parameters
    ----------
    model : :map:`OrthoPDM` or `subclass`
        A linear statistical shape model (Point Distribution Model) that also
        has a global similarity transform that is orthonormalised with the
        shape bases.
    transform_cls : `subclass` of `menpo.transform.Alignment`
        A class of `menpo.transform.Alignment`. The align constructor will be
        called on this with the source and target landmarks. The target is set
        to the points generated from the model using the provide weights - the
        source is either given or set to the model's mean.
    source : `menpo.shape.PointCloud` or ``None``, optional
        The source landmarks of the transform. If ``None``, the mean of the
        model is used.
    """

    def __init__(
        self,
        model: OrthoPDM,
        transform_cls: Callable[[PointCloud, PointCloud], AlignmentWarp],
        source: PointCloud | None = None,
    ) -> None:
        # Check the provided model
        check_model(model, OrthoPDM)
        # Assign attributes
        super(OrthoMDTransform, self).__init__(model, transform_cls, source=source)

    def pseudoinverse(self) -> Self:
        raise NotImplementedError()


# This is pretty hacking - but we basically stole the OrthoPDM's model
class LinearOrthoMDTransform(OrthoPDM, Transform):
    r"""
    A transform that couples an alignment transform to a statistical model
    together with a global similarity transform, such that the weights of the
    transform are fully specified by both the weights of statistical model and
    the weights of the similarity transform. The model is assumed to generate an
    instance which is then transformed by the similarity transform; the result
    defines the target landmarks of the transform. If no source is provided, the
    mean of the model is defined as the source landmarks of the transform.

    This transform (in contrast to the :map:`GlobalMDTransform`)
    additionally orthonormalises both the global and the model basis against
    each other, ensuring that orthogonality and normalization is enforced
    across the unified bases.

    This transform (in contrast to the :map:`OrthoMDTransform`) should be used
    with linear statistical models of dense shapes.

    Parameters
    ----------
    model : `menpo.model.LinearModel`
        A linear statistical shape model.
    sparse_instance : `menpo.shape.PointCloud`
        The source landmarks of the transform.
    """

    def __init__(self, model: PCAModel, sparse_instance: PointCloud) -> None:
        super(LinearOrthoMDTransform, self).__init__(model)
        self._sparse_instance = sparse_instance
        self.W = np.vstack((self.similarity_model.components, self.model.components))
        V = self.W[:, : self.n_dims * self.n_landmarks]
        self.pinv_V = np.linalg.pinv(V)

    @property
    def n_landmarks(self) -> int:
        r"""
        The number of sparse landmarks.

        :type: `int`
        """
        return self._sparse_instance.n_points

    @property
    def dense_target(self) -> PointCloud:
        r"""
        The current dense `menpo.shape.PointCloud` that this object produces.

        :type: `menpo.shape.PointCloud`
        """
        return PointCloud(self.target.points[self.n_landmarks :])

    @property
    def sparse_target(self) -> PointCloud:
        r"""
        The current sparse `menpo.shape.PointCloud` that this object produces.

        :type: `menpo.shape.PointCloud`
        """
        sparse_target = PointCloud(self.target.points[: self.n_landmarks])
        return self._sparse_instance.from_vector(sparse_target.as_vector())

    def set_target(self, new_target: PointCloud) -> None:
        r"""
        Update this object so that it attempts to recreate the ``new_target``.

        Parameters
        ----------
        new_target : `menpo.shape.PointCloud`
            The new target that this object should try and regenerate.
        """
        if new_target.n_points == self.n_landmarks:
            # densify the target
            dense_vector = np.dot(np.dot(new_target.as_vector(), self.pinv_V), self.W)
            new_target = PointCloud(np.reshape(dense_vector, (-1, self.n_dims)))
        OrthoPDM.set_target(self, new_target)

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        return self.target.points[self.n_landmarks :]

    def d_dp(self, points: NDArray[Any] | None) -> NDArray[Any]:
        r"""
        The derivative with respect to the parametrisation changes evaluated at
        points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dp : ``(n_points, n_parameters, n_dims)`` `ndarray`
            The Jacobian with respect to the parametrisation.
        """
        return OrthoPDM.d_dp(self, points)[self.n_landmarks :, ...]
