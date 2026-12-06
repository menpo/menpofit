from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from menpofit.result import ParametricIterativeResult
from menpofit.aam.algorithm.lk import (
    LucasKanadeBaseInterface,
    LucasKanadePatchBaseInterface,
)
from menpofit.differentiable import WarpT

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.image.base import Image
    from menpo.image.masked import MaskedImage
    from menpo.model.pca import PCAModel
    from menpo.shape.pointcloud import PointCloud
    from menpofit.aam.algorithm.lk import Sampling
    from menpofit.transform import LinearOrthoMDTransform
    from menpofit.differentiable import ParametricWarp
    from menpofit.result import ParametricIterativeResult
    from numpy.typing import NDArray


# ----------- INTERFACES -----------
class ATMLucasKanadeStandardInterface(LucasKanadeBaseInterface[WarpT]):
    r"""
    Interface for Lucas-Kanade optimization of standard ATM. Suitable for
    :map:`HolisticATM`.

    Parameters
    ----------
    transform : `subclass` of :map:`DL` and :map:`DX`, optional
        A differential warp transform object, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.
    template : `menpo.image.Image` or subclass
        The image template.
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    """

    def __init__(
        self,
        transform: WarpT,
        template: Image | MaskedImage,
        sampling: Sampling = None,
    ) -> None:
        super(ATMLucasKanadeStandardInterface, self).__init__(
            transform, template, sampling=sampling
        )

    def algorithm_result(  # type: ignore[override]  # an ATM has no appearance model, so no appearance_parameters  # ty: ignore[incompatible-method-override]
        self,
        image: Image,
        shapes: Sequence[Any],
        shape_parameters: Sequence[Any],
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
        costs: Sequence[float] | None = None,
    ) -> ParametricIterativeResult:
        r"""
        Returns an ATM iterative optimization result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image on which the optimization is applied.
        shapes : `list` of `menpo.shape.PointCloud`
            The `list` of shapes per iteration.
        shape_parameters : `list` of `ndarray`
            The `list` of shape parameters per iteration.
        initial_shape : `menpo.shape.PointCloud` or ``None``, optional
            The initial shape from which the fitting process started. If
            ``None``, then no initial shape is assigned.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The ground truth shape that corresponds to the test image.
        costs : `list` of `float` or ``None``, optional
            The `list` of costs per iteration. If ``None``, then it is
            assumed that the cost computation for that particular algorithm
            is not well defined.

        Returns
        -------
        result : :map:`ParametricIterativeResult`
            The optimization result object.
        """
        return ParametricIterativeResult(
            shapes=shapes,
            shape_parameters=shape_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


class ATMLucasKanadeLinearInterface(
    ATMLucasKanadeStandardInterface["LinearOrthoMDTransform"]
):
    r"""
    Interface for Lucas-Kanade optimization of linear ATM. Suitable for
    `menpofit.atm.LinearATM` and `menpofit.atm.LinearMaskedATM`.
    """

    def compose_warp(self, dp: NDArray[Any], inverse: bool) -> None:
        r"""
        Updates the parameters additively: a linear ATM's shape model gives the
        dense points of the warp directly, so there is no warp to compose with.

        Parameters
        ----------
        dp : ``(n_params,)`` `ndarray`
            The increment of the parameters.
        inverse : `bool`
            Whether the increment is of an inverse compositional algorithm,
            whose parameters move by ``-dp``.
        """
        self.transform._from_vector_inplace(
            self.transform.as_vector() + (-dp if inverse else dp)
        )

    def parameter_jacobian(self, inverse: bool) -> NDArray[Any]:
        r"""
        The first order change of the parameters per unit of the increment:
        plus or minus the identity, as the update is additive.

        Parameters
        ----------
        inverse : `bool`
            Whether the parameters move by ``-dp``.

        Returns
        -------
        K : ``(n_params, n_params)`` `ndarray`
        """
        identity = np.eye(self.transform.n_parameters)
        return -identity if inverse else identity

    def algorithm_result(  # type: ignore[override]  # an ATM has no appearance model, so no appearance_parameters
        self,
        image: Image,
        shapes: Sequence[Any],
        shape_parameters: Sequence[Any],
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
        costs: Sequence[float] | None = None,
    ) -> ParametricIterativeResult:
        r"""
        Returns an ATM iterative optimization result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image on which the optimization is applied.
        shapes : `list` of `menpo.shape.PointCloud`
            The `list` of sparse shapes per iteration.
        shape_parameters : `list` of `ndarray`
            The `list` of shape parameters per iteration.
        initial_shape : `menpo.shape.PointCloud` or ``None``, optional
            The initial shape from which the fitting process started. If
            ``None``, then no initial shape is assigned.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The ground truth shape that corresponds to the test image.
        costs : `list` of `float` or ``None``, optional
            The `list` of costs per iteration. If ``None``, then it is
            assumed that the cost computation for that particular algorithm
            is not well defined.

        Returns
        -------
        result : :map:`ParametricIterativeResult`
            The optimization result object.
        """
        # TODO: Separate result for linear ATM that stores both the sparse
        #       and dense shapes per iteration (@patricksnape will fix this)
        # This means that the linear ATM will only store the sparse shapes
        shapes = [self.transform.from_vector(p).sparse_target for p in shape_parameters]
        return ParametricIterativeResult(
            shapes=shapes,
            shape_parameters=shape_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


class ATMLucasKanadePatchInterface(LucasKanadePatchBaseInterface):
    r"""
    Interface for Lucas-Kanade optimization of patch-based ATM. Suitable for
    `menpofit.atm.PatchATM`.
    """

    def algorithm_result(  # type: ignore[override]  # an ATM has no appearance model, so no appearance_parameters  # ty: ignore[incompatible-method-override]
        self,
        image: Image,
        shapes: Sequence[Any],
        shape_parameters: Sequence[Any],
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
        costs: Sequence[float] | None = None,
    ) -> ParametricIterativeResult:
        r"""
        Returns an ATM iterative optimization result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image on which the optimization is applied.
        shapes : `list` of `menpo.shape.PointCloud`
            The `list` of shapes per iteration.
        shape_parameters : `list` of `ndarray`
            The `list` of shape parameters per iteration.
        initial_shape : `menpo.shape.PointCloud` or ``None``, optional
            The initial shape from which the fitting process started. If
            ``None``, then no initial shape is assigned.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The ground truth shape that corresponds to the test image.
        costs : `list` of `float` or ``None``, optional
            The `list` of costs per iteration. If ``None``, then it is
            assumed that the cost computation for that particular algorithm
            is not well defined.

        Returns
        -------
        result : :map:`ParametricIterativeResult`
            The optimization result object.
        """
        return ParametricIterativeResult(
            shapes=shapes,
            shape_parameters=shape_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


# ----------- ALGORITHMS -----------
class LucasKanade(object):
    r"""
    Abstract class for a Lucas-Kanade optimization algorithm.

    Parameters
    ----------
    atm_interface : The ATM interface class. Existing interfaces include:

        ================================= ============================
        'ATMLucasKanadeStandardInterface' Suitable for holistic ATM
        'ATMLucasKanadeLinearInterface'   Suitable for linear ATM
        'ATMLucasKanadePatchInterface'    Suitable for patch-based ATM
        ================================= ============================

    eps : `float`, optional
        Value for checking the convergence of the optimization.
    """

    def __init__(
        self, atm_interface: LucasKanadeBaseInterface, eps: float = 10**-5
    ) -> None:
        self.eps = eps
        self.interface = atm_interface
        self._precompute()

    @property
    def transform(self) -> ParametricWarp:
        r"""
        Returns the model driven differential transform object of the AAM, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.

        :type: `subclass` of :map:`DL` and :map:`DX`
        """
        return self.interface.transform

    @property
    def template(self) -> Image | MaskedImage:
        r"""
        Returns the template of the ATM.

        :type: `menpo.image.Image` or subclass
        """
        return self.interface.template

    def _precompute(self) -> None:
        # grab number of shape and appearance parameters
        self.n = self.transform.n_parameters

        # vectorize template and mask it
        self.t_m = self.template.as_vector()[self.interface.i_mask]

        # compute warp jacobian
        self.dW_dp = self.interface.warp_jacobian()

        # compute shape model prior
        # TODO: Is this correct? It's like modelling no noise at all
        noise_variance = self.interface.shape_model.noise_variance() or 1
        s2 = 1.0 / noise_variance
        L = self.interface.shape_model.eigenvalues
        # no prior on the global (similarity) parameters, which place the shape in the image (as the CLMs have)
        self.s2_inv_L = np.hstack((np.zeros(self.n - len(L)), s2 / L))

    def _map_shape_parameters(self) -> NDArray[Any]:
        # the current shape parameters: the MAP solution of the increment has the prior on those after the update
        return self.transform.as_vector()

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        # K, the first order change of the parameters per unit of the increment: the parameters after the update
        # are p + K dp. Each algorithm's, as it updates its warp (_update_warp)
        raise NotImplementedError


class Compositional(LucasKanade):
    r"""
    Abstract class for defining Compositional ATM optimization algorithms.
    """

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        raise NotImplementedError

    def _update_warp(self) -> None:
        raise NotImplementedError

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: float = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> ParametricIterativeResult:
        r"""
        Execute the optimization algorithm.

        Parameters
        ----------
        image : `menpo.image.Image`
            The input test image.
        initial_shape : `menpo.shape.PointCloud`
            The initial shape from which the optimization will start.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The ground truth shape of the image. It is only needed in order
            to get passed in the optimization result object, which has the
            ability to compute the fitting error.
        max_iters : `int`, optional
            The maximum number of iterations. Note that the algorithm may
            converge, and thus stop, earlier.
        return_costs : `bool`, optional
            If ``True``, then the cost function values will be computed
            during the fitting procedure. Then these cost values will be
            assigned to the returned `fitting_result`. *Note that the costs
            computation increases the computational cost of the fitting. The
            additional computation cost depends on the fitting method. Only
            use this option for research purposes.*
        map_inference : `bool`, optional
            If ``True``, then the solution will be given after performing MAP
            inference.

        Returns
        -------
        fitting_result : :map:`ParametricIterativeResult`
            The parametric iterative fitting result.
        """

        # define cost closure
        def cost_closure(x: NDArray[Any]) -> float:
            return x.T.dot(x)

        # initialize transform
        self.transform.set_target(initial_shape)
        p_list = [self.transform.as_vector()]
        shapes = [self.transform.target]

        # initialize iteration counter and epsilon
        k = 0
        eps = np.inf

        # Compositional Gauss-Newton loop -------------------------------------

        # warp image
        self.i = self.interface.warp(image)
        # vectorize it and mask it
        i_m = self.i.as_vector()[self.interface.i_mask]

        # compute masked error
        self.e_m = i_m - self.t_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(self.e_m)]

        while k < max_iters and eps > self.eps:
            # solve for increments on the shape parameters
            self.dp = self._solve(map_inference)

            # update warp
            s_k = self.transform.target.points
            self._update_warp()
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            self.i = self.interface.warp(image)
            # vectorize it and mask it
            i_m = self.i.as_vector()[self.interface.i_mask]

            # compute masked error
            self.e_m = i_m - self.t_m

            # update costs
            if costs is not None:
                costs.append(cost_closure(self.e_m))

            # test convergence
            eps = np.abs(np.linalg.norm(s_k - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return self.interface.algorithm_result(
            image=image,
            shapes=shapes,
            shape_parameters=p_list,
            initial_shape=initial_shape,
            gt_shape=gt_shape,
            costs=costs,
        )


class ForwardCompositional(Compositional):
    r"""
    Forward Compositional (FC) Gauss-Newton algorithm.
    """

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # compute masked forward Jacobian
        J_m = self.interface.steepest_descent_images(nabla_i, self.dW_dp)
        # compute masked forward Hessian
        JJ_m = J_m.T.dot(J_m)
        # solve for increments on the shape parameters
        if map_inference:
            return self.interface.solve_shape_map(
                JJ_m,
                J_m,
                self.e_m,
                self.s2_inv_L,
                self._map_shape_parameters(),
                K=self._map_parameter_jacobian(),
            )
        else:
            return self.interface.solve_shape_ml(JJ_m, J_m, self.e_m)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Forward Compositional Algorithm"


class InverseCompositional(Compositional):
    r"""
    Inverse Compositional (IC) Gauss-Newton algorithm.
    """

    def _precompute(self) -> None:
        # call super method
        super(InverseCompositional, self)._precompute()
        # compute appearance model mean gradient
        nabla_t = self.interface.gradient(self.template)
        # compute masked inverse Jacobian
        self.J_m = self.interface.steepest_descent_images(-nabla_t, self.dW_dp)
        # compute masked inverse Hessian
        self.JJ_m = self.J_m.T.dot(self.J_m)
        # compute masked Jacobian pseudo-inverse
        self.pinv_J_m = np.linalg.solve(self.JJ_m, self.J_m.T)

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        # solve for increments on the shape parameters
        if map_inference:
            return self.interface.solve_shape_map(
                self.JJ_m,
                self.J_m,
                self.e_m,
                self.s2_inv_L,
                self._map_shape_parameters(),
                K=self._map_parameter_jacobian(),
            )
        else:
            return -self.pinv_J_m.dot(self.e_m)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Inverse Compositional Algorithm"
