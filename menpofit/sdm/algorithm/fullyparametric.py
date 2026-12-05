from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from functools import partial

from menpo.feature import no_op
from menpo.model import PCAVectorModel

from menpofit.error import euclidean_bb_normalised_error
from menpofit.result import MultiScaleParametricIterativeResult
from menpofit.math import IIRLRegression, IRLRegression, OPPRegression
from menpofit.modelinstance import OrthoPDM
from menpofit.visualize import print_progress

from .base import (
    BaseSupervisedDescentAlgorithm,
    compute_parametric_delta_x,
    features_per_patch,
    update_parametric_estimates,
    print_parametric_info,
    build_appearance_model,
    fit_parametric_shape,
)

if TYPE_CHECKING:
    from menpo.image.base import Image
    from menpo.shape.pointcloud import PointCloud
    from collections.abc import Callable
    from menpo.model.pca import PCAVectorModel
    from menpofit.differentiable import ParametricWarp
    from menpofit.result import ParametricIterativeResult
    from numpy.typing import NDArray


class FullyParametricSDAlgorithm(BaseSupervisedDescentAlgorithm):
    r"""
    Abstract class for training a cascaded-regression Supervised Descent
    algorithm that employs parametric shape and appearance models.

    Parameters
    ----------
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    """

    def __init__(
        self,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
    ) -> None:
        super(FullyParametricSDAlgorithm, self).__init__()
        self.regressors = []
        self.shape_model_cls = shape_model_cls
        self.appearance_model_cls = appearance_model_cls
        self.appearance_model: PCAVectorModel | None = None
        self.shape_model: ParametricWarp | None = None

    @property
    def _multi_scale_fitter_result(self) -> type[MultiScaleParametricIterativeResult]:
        # The result class to be used by a multi-scale fitter
        return MultiScaleParametricIterativeResult

    def _compute_delta_x(
        self, gt_shapes: list[PointCloud], current_shapes: list[list[PointCloud]]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        # This is called first - so train shape model here
        if self.shape_model is None:
            self.shape_model = self.shape_model_cls(gt_shapes)

        return compute_parametric_delta_x(gt_shapes, current_shapes, self.shape_model)

    def _update_estimates(
        self,
        estimated_delta_x: NDArray[Any],
        delta_x: NDArray[Any],
        gt_x: NDArray[Any],
        current_shapes: list[list[PointCloud]],
    ) -> None:
        assert self.shape_model is not None  # set by _compute_delta_x
        update_parametric_estimates(
            estimated_delta_x, delta_x, gt_x, current_shapes, self.shape_model
        )

    def _compute_training_features(
        self,
        images: list[Image],
        gt_shapes: list[PointCloud],
        current_shapes: list[list[PointCloud]],
        prefix: str = "",
        verbose: bool = False,
    ) -> NDArray[Any]:
        if self.appearance_model is None:
            self.appearance_model = build_appearance_model(
                images,
                gt_shapes,
                self.patch_shape,
                self.patch_features,
                self.appearance_model_cls,
                verbose=verbose,
                prefix=prefix,
            )

        wrap = partial(
            print_progress,
            prefix="{}Extracting patches".format(prefix),
            end_with_newline=not prefix,
            verbose=verbose,
        )

        features = []
        for im, shapes in wrap(list(zip(images, current_shapes))):
            for s in shapes:
                param_feature = self._compute_test_features(im, s)
                features.append(param_feature)

        return np.vstack(features)

    def _compute_parametric_features(self, patch: NDArray[Any]) -> NDArray[Any]:
        raise NotImplementedError()

    def _compute_test_features(
        self, image: Image, current_shape: PointCloud
    ) -> NDArray[Any]:
        patch_feature = features_per_patch(
            image, current_shape, self.patch_shape, self.patch_features
        )
        return self._compute_parametric_features(patch_feature)

    def _print_regression_info(
        self,
        template_shape: PointCloud,  # not used here
        gt_shapes: list[PointCloud],
        n_perturbations: int,
        delta_x: NDArray[Any],
        estimated_delta_x: NDArray[Any],
        level_index: int,
        prefix: str = "",
    ) -> None:
        assert self.shape_model is not None  # set by _compute_delta_x
        print_parametric_info(
            self.shape_model,
            gt_shapes,
            n_perturbations,
            delta_x,
            estimated_delta_x,
            level_index,
            self._compute_error,
            prefix=prefix,
        )

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        return_costs: bool = False,
        **kwargs: Any,
    ) -> ParametricIterativeResult:
        r"""
        Run the algorithm to an image given an initial shape.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image to be fitted.
        initial_shape : `menpo.shape.PointCloud`
            The initial shape from which the fitting procedure will start.
        gt_shape : `menpo.shape.PointCloud` or ``None``, optional
            The ground truth shape associated to the image.
        return_costs : `bool`, optional
            If ``True``, then the cost function values will be computed
            during the fitting procedure. Then these cost values will be
            assigned to the returned `fitting_result`. *Note that this
            argument currently has no effect and will raise a warning if set
            to ``True``. This is because it is not possible to evaluate the
            cost function of this algorithm.*

        Returns
        -------
        fitting_result: :map:`ParametricIterativeResult`
            The result of the fitting procedure.
        """
        return fit_parametric_shape(
            image, initial_shape, self, gt_shape=gt_shape, return_costs=return_costs
        )


class ParametricAppearanceProjectOut(FullyParametricSDAlgorithm):
    r"""
    Abstract class for training a cascaded-regression Supervised Descent
    algorithm that employs parametric shape and appearance models. The algorithm
    uses the projected-out appearance vectors as features in the regression.
    """

    def _compute_parametric_features(self, patch: NDArray[Any]) -> NDArray[Any]:
        assert self.appearance_model is not None  # built by training
        return self.appearance_model.project_out(patch.ravel())


class ParametricAppearanceWeights(FullyParametricSDAlgorithm):
    r"""
    Abstract class for training a cascaded-regression Supervised Descent
    algorithm that employs parametric shape and appearance models. The algorithm
    uses the projection weights of the appearance vectors as features in the
    regression.
    """

    def _compute_parametric_features(self, patch: NDArray[Any]) -> NDArray[Any]:
        assert self.appearance_model is not None  # built by training
        return self.appearance_model.project(patch.ravel())


class ParametricAppearanceMeanTemplate(FullyParametricSDAlgorithm):
    r"""
    Abstract class for training a cascaded-regression Supervised Descent
    algorithm that employs parametric shape and appearance models. The algorithm
    uses the centered appearance vectors as features in the regression.
    """

    def _compute_parametric_features(self, patch: NDArray[Any]) -> NDArray[Any]:
        assert self.appearance_model is not None  # built by training
        return patch.ravel() - self.appearance_model.mean().ravel()


class FullyParametricWeightsNewton(ParametricAppearanceWeights):
    r"""
    Class for training a cascaded-regression algorithm that employs parametric
    shape and appearance models using Incremental Regularized Linear
    Regression (:map:`IRLRegression`). The algorithm uses the projection
    weights of the appearance vectors as features in the regression.

    Parameters
    ----------
    patch_features : `callable`, optional
        The features to be extracted from the patches of an image.
    patch_shape : `(int, int)`, optional
        The shape of the extracted patches.
    n_iterations : `int`, optional
        The number of iterations (cascades).
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    compute_error : `callable`, optional
        The function to be used for computing the fitting error when training
        each cascade.
    alpha : `float`, optional
        The regularization parameter.
    bias : `bool`, optional
        Flag that controls whether to use a bias term.
    """

    def __init__(
        self,
        patch_features: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
        patch_shape: tuple[int, ...] = (17, 17),
        n_iterations: int = 3,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
        compute_error: Callable[..., float] = euclidean_bb_normalised_error,
        alpha: float = 0,
        bias: bool = True,
    ) -> None:
        super(FullyParametricWeightsNewton, self).__init__(
            shape_model_cls=shape_model_cls, appearance_model_cls=appearance_model_cls
        )

        self._regressor_cls = partial(IRLRegression, alpha=alpha, bias=bias)
        self.patch_shape = patch_shape
        self.patch_features = patch_features
        self.n_iterations = n_iterations
        self._compute_error = compute_error


class FullyParametricMeanTemplateNewton(ParametricAppearanceMeanTemplate):
    r"""
    Class for training a cascaded-regression algorithm that employs parametric
    shape and appearance models using Incremental Regularized Linear
    Regression (:map:`IRLRegression`). The algorithm uses the centered
    appearance vectors as features in the regression.

    Parameters
    ----------
    patch_features : `callable`, optional
        The features to be extracted from the patches of an image.
    patch_shape : `(int, int)`, optional
        The shape of the extracted patches.
    n_iterations : `int`, optional
        The number of iterations (cascades).
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    compute_error : `callable`, optional
        The function to be used for computing the fitting error when training
        each cascade.
    alpha : `float`, optional
        The regularization parameter.
    bias : `bool`, optional
        Flag that controls whether to use a bias term.
    """

    def __init__(
        self,
        patch_features: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
        patch_shape: tuple[int, ...] = (17, 17),
        n_iterations: int = 3,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
        compute_error: Callable[..., float] = euclidean_bb_normalised_error,
        alpha: float = 0,
        bias: bool = True,
    ) -> None:
        super(FullyParametricMeanTemplateNewton, self).__init__(
            shape_model_cls=shape_model_cls, appearance_model_cls=appearance_model_cls
        )

        self._regressor_cls = partial(IRLRegression, alpha=alpha, bias=bias)
        self.patch_shape = patch_shape
        self.patch_features = patch_features
        self.n_iterations = n_iterations
        self._compute_error = compute_error


class FullyParametricProjectOutNewton(ParametricAppearanceProjectOut):
    r"""
    Class for training a cascaded-regression algorithm that employs
    parametric shape and appearance models using Incremental Regularized Linear
    Regression (:map:`IRLRegression`). The algorithm uses the projected-out
    appearance vectors as features in the regression.

    Parameters
    ----------
    patch_features : `callable`, optional
        The features to be extracted from the patches of an image.
    patch_shape : `(int, int)`, optional
        The shape of the extracted patches.
    n_iterations : `int`, optional
        The number of iterations (cascades).
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    compute_error : `callable`, optional
        The function to be used for computing the fitting error when training
        each cascade.
    alpha : `float`, optional
        The regularization parameter.
    bias : `bool`, optional
        Flag that controls whether to use a bias term.
    """

    def __init__(
        self,
        patch_features: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
        patch_shape: tuple[int, ...] = (17, 17),
        n_iterations: int = 3,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
        compute_error: Callable[..., float] = euclidean_bb_normalised_error,
        alpha: float = 0,
        bias: bool = True,
    ) -> None:
        super(FullyParametricProjectOutNewton, self).__init__(
            shape_model_cls=shape_model_cls, appearance_model_cls=appearance_model_cls
        )

        self._regressor_cls = partial(IRLRegression, alpha=alpha, bias=bias)
        self.patch_shape = patch_shape
        self.patch_features = patch_features
        self.n_iterations = n_iterations
        self._compute_error = compute_error


class FullyParametricProjectOutGaussNewton(ParametricAppearanceProjectOut):
    r"""
    Class for training a cascaded-regression algorithm that employs parametric
    shape and appearance models using Indirect Incremental Regularized Linear
    Regression (:map:`IIRLRegression`). The algorithm uses the projected-out
    appearance vectors as features in the regression.

    Parameters
    ----------
    patch_features : `callable`, optional
        The features to be extracted from the patches of an image.
    patch_shape : `(int, int)`, optional
        The shape of the extracted patches.
    n_iterations : `int`, optional
        The number of iterations (cascades).
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    compute_error : `callable`, optional
        The function to be used for computing the fitting error when training
        each cascade.
    alpha : `float`, optional
        The regularization parameter.
    bias : `bool`, optional
        Flag that controls whether to use a bias term.
    alpha2 : `float`, optional
        The regularization parameter of the Hessian matrix ``J J^T``. It is
        absolute, so it depends on the scale of the features: the default
        suits pixel features in ``[0, 1]`` and keeps the pseudo-inverse
        from amplifying the near-zero singular values of ``J``.
    """

    def __init__(
        self,
        patch_features: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
        patch_shape: tuple[int, ...] = (17, 17),
        n_iterations: int = 3,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
        compute_error: Callable[..., float] = euclidean_bb_normalised_error,
        alpha: float = 0,
        bias: bool = True,
        alpha2: float = 1e-4,
    ) -> None:
        super(FullyParametricProjectOutGaussNewton, self).__init__(
            shape_model_cls=shape_model_cls, appearance_model_cls=appearance_model_cls
        )

        self._regressor_cls = partial(
            IIRLRegression, alpha=alpha, bias=bias, alpha2=alpha2
        )
        self.patch_shape = patch_shape
        self.patch_features = patch_features
        self.n_iterations = n_iterations
        self._compute_error = compute_error


class FullyParametricProjectOutOPP(ParametricAppearanceProjectOut):
    r"""
    Class for training a cascaded-regression algorithm that employs parametric
    shape and appearance models using Multivariate Linear Regression with
    Orthogonal Procrustes Problem reconstructions (:map:`OPPRegression`).

    Parameters
    ----------
    patch_features : `callable`, optional
        The features to be extracted from the patches of an image.
    patch_shape : `(int, int)`, optional
        The shape of the extracted patches.
    n_iterations : `int`, optional
        The number of iterations (cascades).
    shape_model_cls : `subclass` of :map:`PDM`, optional
        The class to be used for building the shape model. The most common
        choice is :map:`OrthoPDM`.
    appearance_model_cls : `menpo.model.PCAVectorModel` or `subclass`
        The class to be used for building the appearance model.
    compute_error : `callable`, optional
        The function to be used for computing the fitting error when training
        each cascade.
    bias : `bool`, optional
        Flag that controls whether to use a bias term.
    """

    def __init__(
        self,
        patch_features: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
        patch_shape: tuple[int, ...] = (17, 17),
        n_iterations: int = 3,
        shape_model_cls: Callable[[list[PointCloud]], ParametricWarp] = OrthoPDM,
        appearance_model_cls: Callable[[NDArray[Any]], PCAVectorModel] = PCAVectorModel,
        compute_error: Callable[..., float] = euclidean_bb_normalised_error,
        bias: bool = True,
    ) -> None:
        super(FullyParametricProjectOutOPP, self).__init__(
            shape_model_cls=shape_model_cls, appearance_model_cls=appearance_model_cls
        )

        self._regressor_cls = partial(OPPRegression, bias=bias)
        self.patch_shape = patch_shape
        self.patch_features = patch_features
        self.n_iterations = n_iterations
        self._compute_error = compute_error
