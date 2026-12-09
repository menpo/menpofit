from __future__ import annotations

from typing import Any, cast, TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from menpofit.base import build_grid
from menpofit.checks import check_model
from menpofit.modelinstance import OrthoPDM

from .result import UnifiedAAMCLMAlgorithmResult

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.image.base import Image
    from menpo.image.masked import MaskedImage
    from menpofit.modelinstance import OrthoPDM
    from menpofit.transform import OrthoMDTransform
    from menpo.shape.pointcloud import PointCloud
    from menpofit.aam.algorithm.lk import LucasKanadeStandardInterface
    from menpofit.clm.expert.ensemble import CorrelationFilterExpertEnsemble
    from menpofit.unified_aam_clm.result import UnifiedAAMCLMAlgorithmResult
    from numpy.typing import NDArray

multivariate_normal: Any = None  # expensive, from scipy.stats


# Abstract Interface for AAM Algorithms ---------------------------------------


class UnifiedAlgorithm(object):
    r"""
    Base interface for optimization of a Unified AAM-CLM model.

    Parameters
    ----------
    aam_interface : : `subclass` of :map:`LucasKanadeBaseInterface`,
        Concrete instantiation of an interface for Lucas-Kanade optimization of
        standard AAMs.
    expert_ensemble : `subclass` of :map:`ExpertEnsemble`,
        A trained ensemble of experts.
    patch_shape : (`int`, `int`)
        The shape of the patches.
    eps : `float`, optional
        Value for checking the convergence of the optimization.
    appearance_variance : `float` or ``None``, optional
        The variance :math:`\sigma^2` of the AAM term's residual, which weighs it against the CLM term (whose
        variance is the shape model's noise variance :math:`\rho^2`): the residual variance of an unseen image,
        tempered for the correlation of its pixels. The fitter takes it from the model's held-out residual
        (:meth:`HeldOutResidual.tempered_variance`). If ``None``, the appearance model's noise variance, which is
        the training images' residual variance, so the AAM term is weighted too heavily.
    """

    def __init__(
        self,
        aam_interface: LucasKanadeStandardInterface[OrthoMDTransform],
        expert_ensemble: CorrelationFilterExpertEnsemble,
        patch_shape: Sequence[Any],
        eps: float = 10**-5,
        appearance_variance: float | None = None,
        **kwargs: Any,
    ) -> None:

        # AAM part ------------------------------------------------------------
        self.interface = aam_interface
        self.appearance_model = self.interface.appearance_model
        self.template = self.appearance_model.mean()
        self.transform = self.interface.transform
        check_model(self.transform.pdm, OrthoPDM)

        # CLM part ------------------------------------------------------------
        self.expert_ensemble = expert_ensemble
        self.patch_shape = patch_shape
        self.pdm: OrthoPDM = self.transform.pdm

        # Unified part --------------------------------------------------------
        self.eps = eps
        self.appearance_variance = appearance_variance
        self._precompute()

    def _aam_inverse_variance(self) -> float:
        # 1 / sigma2 of the AAM term
        if self.appearance_variance is None:
            return self.appearance_model.inverse_noise_variance()
        return 1.0 / self.appearance_variance

    def _precompute(self, **kwargs: Any) -> None:
        # Mask Appearance Model
        self._U = self.appearance_model.components.T
        self._U_m = self._U[self.interface.i_mask, :]
        self._pinv_U = np.linalg.pinv(self._U_m).T
        # grab appearance model mean
        self.a_bar = self.appearance_model.mean()
        # vectorize it and mask it
        self.a_bar_m = self.a_bar.as_vector()[self.interface.i_mask]

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: float = 20,
        return_costs: bool = False,
        prior: bool = False,
        a: float = 0.5,
    ) -> UnifiedAAMCLMAlgorithmResult:
        raise NotImplementedError

    def _update_warp(self, dp: NDArray[Any]) -> None:
        self.transform._from_vector_inplace(self.transform.as_vector() + dp)

    # The unified cost, with a in [0, 1] weighting the AAM and CLM terms, is
    #
    #   a / sigma2 |P e_aam|^2 + (1 - a) / rho2 |e_clm|^2 [+ p^T Lambda^-1 p]
    #
    # where P projects out the appearance subspace and the prior term (a
    # Gaussian prior on the shape weights, none on the similarity) is only
    # there if ``prior``. Its Gauss-Newton matrix and (negative half) gradient
    # follow; the step solves gauss_newton_matrix dp = descent_direction.

    def _set_shape_prior(self) -> None:
        sim_prior = np.zeros((4,))
        transform_prior = 1 / self.pdm.model.eigenvalues
        self._j_prior = np.hstack((sim_prior, transform_prior))

    def _gauss_newton_matrix(
        self, h_aam: NDArray[Any], a: float, prior: bool
    ) -> NDArray[Any]:
        h = a * h_aam + (1 - a) * self._h_clm
        if prior:
            h = h + np.diag(self._j_prior)
        return h

    def _descent_direction(
        self,
        j_aam: NDArray[Any],
        e_aam: NDArray[Any],
        e_clm: NDArray[Any],
        a: float,
        prior: bool,
    ) -> NDArray[Any]:
        b = a * j_aam.T.dot(e_aam) + (1 - a) * self._j_clm.T.dot(e_clm)
        if prior:
            b = b - self._j_prior * self.transform.as_vector()
        return b

    def _cost(
        self, e_aam: NDArray[Any], e_clm: NDArray[Any], a: float, prior: bool
    ) -> float:
        e_po = e_aam - self._U_m.dot(self._pinv_U.T.dot(e_aam))
        cost = a * self._inv_sigma2 * e_po.dot(e_po)
        cost += (1 - a) * self._inv_rho2 * e_clm.dot(e_clm)
        if prior:
            p = self.transform.as_vector()
            cost += p.dot(self._j_prior * p)
        return float(cost)

    _inv_sigma2: float
    _h_clm: NDArray[Any]
    _j_clm: NDArray[Any]

    def _precompute_clm(self) -> None:
        global multivariate_normal
        if multivariate_normal is None:
            from scipy.stats import multivariate_normal  # expensive

        # set inverse rho2
        self._inv_rho2 = self.pdm.model.inverse_noise_variance()

        # compute Gaussian-KDE grid. The landmarks are the shape model's plus
        # isotropic Gaussian noise of variance rho2 (the PDM noise variance),
        # so the likelihood of a landmark at a candidate y of the response map
        # is N(y; s_i(p), rho2 I): that is the kernel of the mean-shift
        # (E-step), and the 1 / rho2 weighting of the CLM error below its
        # M-step.
        self._sampling_grid = build_grid(self.patch_shape)
        mean = np.zeros(self.transform.n_dims)
        mvn = multivariate_normal(mean=mean, cov=1 / self._inv_rho2)
        self._kernel_grid = mvn.pdf(self._sampling_grid)

        # compute CLM jacobian
        j_clm = np.rollaxis(self.pdm.d_dp(None), -1, 1)
        j_clm = j_clm.reshape((-1, j_clm.shape[-1]))
        self._j_clm = self._inv_rho2 * j_clm

        # compute CLM hessian
        self._h_clm = self._j_clm.T.dot(j_clm)

    def _compute_clm_error(self, image: Image) -> NDArray[Any]:
        target = self.transform.target
        # get all (x, y) pairs being considered
        yxs = target.points[:, None, None, ...] + self._sampling_grid

        # compute parts response
        parts_response = self.expert_ensemble.predict_probability(
            image, target
        ).squeeze()
        parts_response[np.logical_not(np.isfinite(parts_response))] = 0.5

        # compute parts kernel
        parts_kernel = parts_response * self._kernel_grid
        parts_kernel /= np.sum(parts_kernel, axis=(-2, -1))[..., None, None]

        # compute mean shift target
        mean_shift_target = np.sum(parts_kernel[..., None] * yxs, axis=(-3, -2))

        # compute (shape) error term
        return mean_shift_target.ravel() - target.as_vector()


# Concrete Implementations of AAM Algorithm -----------------------------------


class ProjectOutRegularisedLandmarkMeanShift(UnifiedAlgorithm):
    r"""
    Project-Out Inverse Compositional + Regularized Landmark Mean Shift
    """

    def _precompute(self, **kwargs: Any) -> None:
        super(ProjectOutRegularisedLandmarkMeanShift, self)._precompute()
        # AAM part ------------------------------------------------------------

        # sample appearance model
        self._U = self._U[self.interface.i_mask, :]

        # compute model's gradient
        nabla_t = self.interface.gradient(self.template)

        # compute warp jacobian
        dw_dp = self.interface.warp_jacobian()

        # set inverse sigma2
        self._inv_sigma2 = self._aam_inverse_variance()

        # compute AAM jacobian
        j = self.interface.steepest_descent_images(nabla_t, dw_dp)
        j_po = j - self._U.dot(self._pinv_U.T.dot(j))
        self._j_aam = self._inv_sigma2 * j_po

        # compute inverse hessian
        self._h_aam = self._j_aam.T.dot(j_po)

        # CLM part ------------------------------------------------------------
        self._precompute_clm()

        # Unified part --------------------------------------------------------
        self._set_shape_prior()

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: float = 20,
        return_costs: bool = False,
        prior: bool = False,
        a: float = 0.5,
    ) -> UnifiedAAMCLMAlgorithmResult:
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
            assigned to the returned `fitting_result`. Note that the costs
            computation increases the computational cost of the fitting. The
            additional computation cost depends on the fitting method. Only
            use this option for research purposes.
        prior : `bool`, optional
            If ``True``, use a Gaussian priors over the latent shape and
            appearance spaces.
            see the reference [1]_ section 3.1.1 for details.
        a : ``[0, 1]`` `float`, optional
            Weight of the AAM term against the CLM term. The optimised cost is
            ``a / sigma2 |P e_aam|^2 + (1 - a) / rho2 |e_clm|^2``, plus
            ``p^T Lambda^-1 p`` if ``prior``, where ``P`` projects out the
            appearance subspace, ``sigma2`` is the AAM term's variance (the
            algorithm's ``appearance_variance``) and ``rho2`` the shape
            model's noise variance. See [1]_ section 5 equations (25) & (26)
            and footnote 6. From poor initialisations a larger ``a`` (about
            0.75) fits better.

        Returns
        -------
        fitting_result : :map:`UnifiedAAMCLMAlgorithmResult`
            The parametric iterative fitting result.

        References
        ----------
        .. [1] J. Alabort-i-Medina, and S. Zafeiriou. "Unifying holistic and
            parts-based deformable model fitting." Proceedings of the IEEE
            Conference on Computer Vision and Pattern Recognition. 2015.
        """

        # the Gauss-Newton matrix is fixed: factorise it once
        h_factor = cho_factor(self._gauss_newton_matrix(self._h_aam, a, prior))

        # initialize transform
        self.transform.set_target(initial_shape)
        p_list = [self.transform.as_vector()]
        shapes = [self.transform.target]

        # initialize iteration counter and epsilon
        k = 0
        eps = np.inf

        # AAM part --------------------------------------------------------
        # warp image
        i = self.interface.warp(image)
        # vectorize it and mask it
        masked_i = i.as_vector()[self.interface.i_mask]

        # compute masked error
        e_aam = self.a_bar_m - masked_i

        # CLM part --------------------------------------------------------
        e_clm = self._compute_clm_error(image)

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [self._cost(e_aam, e_clm, a, prior)]

        while k < max_iters and eps > self.eps:
            # compute gauss-newton parameter updates
            b = self._descent_direction(self._j_aam, e_aam, e_clm, a, prior)
            dp = cho_solve(h_factor, b)

            # update warp
            target = self.transform.target
            self._update_warp(dp)
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # AAM part --------------------------------------------------------
            # warp image
            i = self.interface.warp(image)
            # vectorize it and mask it
            masked_i = i.as_vector()[self.interface.i_mask]

            # compute masked error
            e_aam = self.a_bar_m - masked_i

            # CLM part --------------------------------------------------------
            e_clm = self._compute_clm_error(image)

            # update costs
            if costs is not None:
                costs.append(self._cost(e_aam, e_clm, a, prior))

            # test convergence
            eps = np.abs(np.linalg.norm(target.points - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return UnifiedAAMCLMAlgorithmResult(
            shapes=shapes,
            shape_parameters=p_list,
            appearance_parameters=None,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


class AlternatingRegularisedLandmarkMeanShift(UnifiedAlgorithm):
    r"""
    Alternating Inverse Compositional + Regularized Landmark Mean Shift
    """

    def _precompute(self, **kwargs: Any) -> None:
        super(AlternatingRegularisedLandmarkMeanShift, self)._precompute()
        # AAM part ------------------------------------------------------------

        # compute warp jacobian
        self._dw_dp = self.interface.warp_jacobian()

        # set inverse sigma2
        self._inv_sigma2 = self._aam_inverse_variance()

        # CLM part ------------------------------------------------------------
        self._precompute_clm()

        # Unified part --------------------------------------------------------
        self._set_shape_prior()

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: float = 20,
        return_costs: bool = False,
        prior: bool = False,
        a: float = 0.5,
    ) -> UnifiedAAMCLMAlgorithmResult:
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
            assigned to the returned `fitting_result`. Note that the costs
            computation increases the computational cost of the fitting. The
            additional computation cost depends on the fitting method. Only
            use this option for research purposes.
        prior : `bool`, optional
            If ``True``, use a Gaussian priors over the latent shape and
            appearance spaces.
            see the reference [1]_ section 3.1.1 for details.
        a : ``[0, 1]`` `float`, optional
            Weight of the AAM term against the CLM term. The optimised cost is
            ``a / sigma2 |P e_aam|^2 + (1 - a) / rho2 |e_clm|^2``, plus
            ``p^T Lambda^-1 p`` if ``prior``, where ``P`` projects out the
            appearance subspace, ``sigma2`` is the AAM term's variance (the
            algorithm's ``appearance_variance``) and ``rho2`` the shape
            model's noise variance. See [1]_ section 5 equations (25) & (26)
            and footnote 6. From poor initialisations a larger ``a`` (about
            0.75) fits better.

        Returns
        -------
        fitting_result : :map:`UnifiedAAMCLMAlgorithmResult`
            The parametric iterative fitting result.

        References
        ----------
        .. [1] J. Alabort-i-Medina, and S. Zafeiriou. "Unifying holistic and
            parts-based deformable model fitting." Proceedings of the IEEE
            Conference on Computer Vision and Pattern Recognition. 2015.
        """

        # initialize transform
        self.transform.set_target(initial_shape)
        p_list = [self.transform.as_vector()]
        shapes = [self.transform.target]

        # initialize iteration counter and epsilon
        k = 0
        eps = np.inf

        # AAM part --------------------------------------------------------

        # warp image
        i = self.interface.warp(image)
        # mask warped image
        masked_i = i.as_vector()[self.interface.i_mask]

        # reconstruct appearance
        c = self._pinv_U.T.dot(masked_i - self.a_bar_m)
        t = self._U.dot(c) + self.a_bar.as_vector()
        self.template = self.template.from_vector(t)
        c_list = [c]

        # compute (image) error
        e_aam = self.template.as_vector()[self.interface.i_mask] - masked_i

        # CLM part --------------------------------------------------------
        e_clm = self._compute_clm_error(image)

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [self._cost(e_aam, e_clm, a, prior)]

        while k < max_iters and eps > self.eps:
            # compute model gradient
            nabla_t = self.interface.gradient(self.template)

            # compute AAM jacobian
            j = self.interface.steepest_descent_images(nabla_t, self._dw_dp)
            j_aam = self._inv_sigma2 * j

            # compute AAM hessian
            h_aam = j_aam.T.dot(j)

            # compute Gauss-Newton parameter updates
            h = self._gauss_newton_matrix(h_aam, a, prior)
            b = self._descent_direction(j_aam, e_aam, e_clm, a, prior)
            dp = cho_solve(cho_factor(h), b)

            # update warp
            target = self.transform.target
            self._update_warp(dp)
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            i = self.interface.warp(image)
            # mask warped image
            masked_i = i.as_vector()[self.interface.i_mask]

            # update appearance parameters
            c = self._pinv_U.T.dot(masked_i - self.a_bar_m)
            t = self._U.dot(c) + self.a_bar.as_vector()
            self.template = self.template.from_vector(t)
            c_list.append(c)

            # compute (image) error
            e_aam = self.template.as_vector()[self.interface.i_mask] - masked_i
            e_clm = self._compute_clm_error(image)

            # update costs
            if costs is not None:
                costs.append(self._cost(e_aam, e_clm, a, prior))

            # test convergence
            eps = np.abs(np.linalg.norm(target.points - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return UnifiedAAMCLMAlgorithmResult(
            shapes=shapes,
            shape_parameters=p_list,
            appearance_parameters=c_list,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )
