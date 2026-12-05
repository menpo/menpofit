from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING

import abc

if TYPE_CHECKING:
    from menpo.shape import PointCloud
    from numpy.typing import NDArray


class DP(object):
    r"""
    Object that is able to take its own derivative with respect to the
    parametrisation.

    The parametrisation of objects is typically defined by the
    `menpo.base.Vectorizable` interface. As a result, :map:`DP` is a mix-in
    that should be inherited along with `menpo.base.Vectorizable`.
    """

    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def d_dp(self, points: NDArray[Any]) -> NDArray[Any]:
        r"""
        The derivative of this spatial object with respect to the
        parametrisation changes evaluated at points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dp : ``(n_points, n_parameters, n_dims)`` `ndarray`
            The Jacobian with respect to the parametrisation.

            ``d_dp[i, j, k]`` is the scalar differential change that the
            ``k``'th dimension of the ``i``'th point experiences due to a first
            order change in the ``j``'th scalar in the parametrisation vector.
        """


class DX(object):
    r"""
    Object that is able to take its own derivative with respect to spatial
    changes.
    """

    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def d_dx(self, points: NDArray[Any]) -> NDArray[Any]:
        r"""
        The first order derivative of this spatial object with respect to
        spatial changes evaluated at points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dx : ``(n_points, n_dims, n_dims)`` `ndarray`
            The Jacobian wrt spatial changes.

            ``d_dx[i, j, k]`` is the scalar differential change that the
            ``j``'th dimension of the ``i``'th point experiences due to a first
            order change in the ``k``'th dimension.

            It may be the case that the Jacobian is constant across space -
            in this case axis zero may have length ``1`` to allow for
            broadcasting.
        """


class DL(object):
    r"""
    Object that is able to take its own derivative with respect to landmark
    changes.
    """

    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def d_dl(self, points: NDArray[Any]) -> NDArray[Any]:
        r"""
        The derivative of this spatial object with respect to spatial changes
        in anchor landmark points or centres, evaluated at points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dl : ``(n_points, n_centres, n_dims)`` `ndarray`
            The Jacobian wrt landmark changes.

            ``d_dl[i, k, m]`` is the scalar differential change that the
            any dimension of the ``i``'th point experiences due to a first order
            change in the ``m``'th dimension of the ``k``'th landmark point.

            Note that at present this assumes that the change in every
            dimension is equal.
        """


class ParametricWarp(Protocol):
    r"""
    What the fitting algorithms need of a warp that has a parametrisation: it
    can be set to a target shape, vectorized and rebuilt from its parameters, and
    it takes its derivative with respect to the parameters. The model-driven
    transforms and the point distribution models (:map:`OrthoPDM` and friends)
    all have this interface. The arguments are positional: the implementations
    name them differently.
    """

    @property
    def n_parameters(self) -> int: ...
    @property
    def target(self) -> PointCloud: ...
    def set_target(self, target: PointCloud, /) -> object: ...
    def as_vector(self) -> NDArray[Any]: ...
    def from_vector(self, vector: NDArray[Any], /) -> Any: ...
    def _from_vector_inplace(self, vector: NDArray[Any], /) -> None: ...
    def d_dp(self, points: NDArray[Any] | None, /) -> NDArray[Any]: ...


if TYPE_CHECKING:
    from typing_extensions import TypeVar

    #: The warp a fitting interface drives (a :map:`ParametricWarp`, the default, so a bare interface drives any)
    WarpT = TypeVar("WarpT", bound=ParametricWarp, default=ParametricWarp)
else:
    from typing import TypeVar

    WarpT = TypeVar("WarpT")


class AlignmentWarp(Protocol):
    r"""
    What the model-driven transforms need of the alignment transform that they
    wrap (e.g. :map:`DifferentiablePiecewiseAffine` or
    :map:`DifferentiableThinPlateSplines`): it applies to points, can be set to
    a target shape and takes its derivatives with respect to the landmarks and
    to the spatial coordinates.
    """

    @property
    def source(self) -> PointCloud: ...
    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]: ...
    def set_target(self, target: PointCloud, /) -> object: ...
    def d_dl(self, points: NDArray[Any], /) -> NDArray[Any]: ...
    def d_dx(self, points: NDArray[Any], /) -> NDArray[Any]: ...
