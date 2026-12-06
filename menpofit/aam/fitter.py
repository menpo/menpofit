from __future__ import annotations

from typing import Any, TYPE_CHECKING

import warnings

import numpy as np
from copy import deepcopy

from menpo.base import name_of_callable
from menpo.transform import AlignmentUniformScale
from menpo.image import Image, MaskedImage

from menpofit.fitter import MultiScaleParametricFitter, noisy_shape_from_bounding_box
from menpofit.sdm import SupervisedDescentFitter
import menpofit.checks as checks
from menpofit.result import MultiScaleParametricIterativeResult

from .algorithm.lk import WibergInverseCompositional
from .algorithm.sd import ProjectOutNewton
from .result import AAMResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from menpo.image.base import Image
    from menpo.shape.pointcloud import PointCloud
    from menpo.transform.homogeneous.affine import Affine
    from menpofit.aam.algorithm.lk import LucasKanade, LucasKanadeBaseInterface
    from menpofit.aam.base import AAM
    from menpofit.sdm.algorithm.base import BaseSupervisedDescentAlgorithm
    from numpy.typing import NDArray


class AAMFitter(MultiScaleParametricFitter):
    r"""
    Abstract class for defining an AAM fitter.

    .. note:: When using a method with a parametric shape model, the first step
              is to **reconstruct the initial shape** using the shape model. The
              generated reconstructed shape is then used as initialisation for
              the iterative optimisation. This step takes place at each scale
              and it is not considered as an iteration, thus it is not counted
              for the provided `max_iters`.

    Parameters
    ----------
    aam : :map:`AAM` or `subclass`
        The trained AAM model.
    algorithms : `list` of `class`
        The list of algorithm objects that will perform the fitting per scale.
    """

    def __init__(self, aam: AAM, algorithms: Sequence[Any]) -> None:
        self._model = aam
        assert aam.reference_shape is not None  # set when the AAM is trained
        # Call superclass
        super(AAMFitter, self).__init__(
            scales=aam.scales,
            reference_shape=aam.reference_shape,
            holistic_features=aam.holistic_features,
            algorithms=algorithms,
        )

    @property
    def aam(self) -> AAM:
        r"""
        The trained AAM model.

        :type: :map:`AAM` or `subclass`
        """
        return self._model

    def _fitter_result(
        self,
        image: Image,
        algorithm_results: Sequence[Any],
        affine_transforms: list[Affine],
        scale_transforms: Sequence[Any],
        gt_shape: PointCloud | None = None,
    ) -> AAMResult:
        r"""
        Function the creates the multi-scale fitting result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image that was fitted.
        algorithm_results : `list` of :map:`AAMAlgorithmResult` or subclass
            The list of fitting result per scale.
        affine_transforms : `list` of `menpo.transform.Affine`
            The list of affine transforms per scale that are the inverses of the
            transformations introduced by the rescale wrt the reference shape as
            well as the feature extraction.
        scale_transforms : `list` of `menpo.shape.Scale`
            The list of inverse scaling transforms per scale.
        gt_shape : `menpo.shape.PointCloud`, optional
            The ground truth shape associated to the image.

        Returns
        -------
        fitting_result : :map:`AAMResult` or subclass
            The multi-scale fitting result containing the result of the fitting
            procedure.
        """
        return AAMResult(
            results=algorithm_results,
            scales=self.scales,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            image=image,
            gt_shape=gt_shape,
        )


def _prior_weights(
    aam: AAM,
    interfaces: Sequence[LucasKanadeBaseInterface[Any]],
    prior_weight: float | Sequence[float] | None,
) -> list[float | None]:
    # the MAP priors' weight per scale: the given one, or the AAM's held-out residual's for the appearance model's
    # number of components and the interface's sampling
    if prior_weight is not None:
        return list(
            checks.check_multi_scale_param(
                aam.n_scales, (int, float), "prior_weight", prior_weight
            )
        )
    residuals = getattr(aam, "appearance_residuals", None) or [None] * aam.n_scales
    if any(r is None for r in residuals):
        warnings.warn(
            "The AAM has no held-out residual (it was trained on fewer than 4 images, or by an older menpofit): "
            "MAP inference weighs its priors by the appearance models' noise variance, which makes them too "
            "weak. Retrain the AAM, or give a prior_weight."
        )
    return [
        None
        if r is None
        else r.tempered_variance(
            i.appearance_model.n_components, n_sampled=len(i.i_mask)
        )
        for r, i in zip(residuals, interfaces)
    ]


class LucasKanadeAAMFitter(AAMFitter):
    r"""
    Class for defining an AAM fitter using the Lucas-Kanade optimisation.

    .. note:: When using a method with a parametric shape model, the first step
              is to **reconstruct the initial shape** using the shape model. The
              generated reconstructed shape is then used as initialisation for
              the iterative optimisation. This step takes place at each scale
              and it is not considered as an iteration, thus it is not counted
              for the provided `max_iters`.

    Parameters
    ----------
    aam : :map:`AAM` or `subclass`
        The trained AAM model.
    lk_algorithm_cls : `class`, optional
        The Lukas-Kanade optimisation algorithm that will get applied. The
        possible algorithms are:

        ============================================== =====================
        Class                                          Method
        ============================================== =====================
        :map:`AlternatingForwardCompositional`         Alternating
        :map:`AlternatingInverseCompositional`
        :map:`ModifiedAlternatingForwardCompositional` Modified Alternating
        :map:`ModifiedAlternatingInverseCompositional`
        :map:`ProjectOutForwardCompositional`          Project-Out
        :map:`ProjectOutInverseCompositional`
        :map:`SimultaneousForwardCompositional`        Simultaneous
        :map:`SimultaneousInverseCompositional`
        :map:`WibergForwardCompositional`              Wiberg
        :map:`WibergInverseCompositional`
        ============================================== =====================

    n_shape : `int` or `float` or `list` of those or ``None``, optional
        The number of shape components that will be used. If `int`, then it
        defines the exact number of active components. If `float`, then it
        defines the percentage of variance to keep. If `int` or `float`, then
        the provided value will be applied for all scales. If `list`, then it
        defines a value per scale. If ``None``, then all the available
        components will be used. Note that this simply sets the active
        components without trimming the unused ones. Also, the available
        components may have already been trimmed to `max_shape_components`
        during training.
    n_appearance : `int` or `float` or `list` of those or ``None``, optional
        The number of appearance components that will be used. If `int`, then it
        defines the exact number of active components. If `float`, then it
        defines the percentage of variance to keep. If `int` or `float`, then
        the provided value will be applied for all scales. If `list`, then it
        defines a value per scale. If ``None``, then all the available
        components will be used. Note that this simply sets the active
        components without trimming the unused ones. Also, the available
        components may have already been trimmed to `max_appearance_components`
        during training.
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it
        explicitly defines the sampling mask. If ``None``, then no
        sub-sampling is applied.
    prior_weight : `float` or `list` of `float` or ``None``, optional
        The weight of the shape and appearance priors of MAP inference
        (``map_inference=True``), relative to the sum of squared residuals, per
        scale or for all scales. If ``None``, it is estimated from the AAM's
        held-out residual for the number of appearance components that are used
        (:meth:`HeldOutResidual.tempered_variance`). A larger weight keeps the fit
        closer to the mean shape and appearance, which helps from poor starts.
    """

    def __init__(
        self,
        aam: AAM,
        lk_algorithm_cls: Callable[..., LucasKanade] = WibergInverseCompositional,
        n_shape: Sequence[Any] | float | None = None,
        n_appearance: Sequence[Any] | float | None = None,
        sampling: int | NDArray[Any] | Sequence[Any] | None = None,
        prior_weight: float | Sequence[float] | None = None,
    ) -> None:
        # Check parameters. The fitter works on its own trimmed copy of the AAM:
        # the one that was given is not changed
        aam = checks.trimmed_copy(
            aam, shape_models=n_shape, appearance_models=n_appearance
        )
        self._sampling = checks.check_sampling(sampling, aam.n_scales)

        # Get list of algorithm objects per scale
        interfaces = aam.build_fitter_interfaces(self._sampling)
        weights = _prior_weights(aam, interfaces, prior_weight)
        algorithms = [
            lk_algorithm_cls(interface, prior_weight=w)
            for interface, w in zip(interfaces, weights)
        ]

        # Call superclass
        super(LucasKanadeAAMFitter, self).__init__(aam=aam, algorithms=algorithms)

    def appearance_reconstructions(
        self, appearance_parameters: list[NDArray[Any]], n_iters_per_scale: list[int]
    ) -> list[Image] | list[NDArray[Any]]:
        r"""
        Method that generates the appearance reconstructions given a set of
        appearance parameters. This is to be combined with a :map:`AAMResult`
        object, in order to generate the appearance reconstructions of a
        fitting procedure.

        Parameters
        ----------
        appearance_parameters : `list` of ``(n_params,)`` `ndarray`
            A set of appearance parameters per fitting iteration. It can be
            retrieved as a property of an :map:`AAMResult` object.
        n_iters_per_scale : `list` of `int`
            The number of iterations per scale. This is necessary in order to
            figure out which appearance parameters correspond to the model of
            each scale. It can be retrieved as a property of a :map:`AAMResult`
            object.

        Returns
        -------
        appearance_reconstructions : `list` of `menpo.image.Image`
            `List` of the appearance reconstructions that correspond to the
            provided parameters.
        """
        return self.aam.appearance_reconstructions(
            appearance_parameters=appearance_parameters,
            n_iters_per_scale=n_iters_per_scale,
        )

    def warped_images(
        self, image: Image, shapes: list[PointCloud]
    ) -> list[Image] | list[NDArray[Any]]:
        r"""
        Given an input test image and a list of shapes, it warps the image
        into the shapes. This is useful for generating the warped images of a
        fitting procedure stored within an :map:`AAMResult`.

        Parameters
        ----------
        image : `menpo.image.Image` or `subclass`
            The input image to be warped.
        shapes : `list` of `menpo.shape.PointCloud`
            The list of shapes in which the image will be warped. The shapes
            are obtained during the iterations of a fitting procedure.

        Returns
        -------
        warped_images : `list` of `menpo.image.MaskedImage` or `ndarray`
            The warped images.
        """
        return self.algorithms[-1].interface.warped_images(image=image, shapes=shapes)

    def __str__(self) -> str:
        # Compute scale info strings
        scales_info = []
        lvl_str_tmplt = r"""   - Scale {}
     - {} active shape components
     - {} similarity transform components
     - {} active appearance components"""
        for k, s in enumerate(self.scales):
            scales_info.append(
                lvl_str_tmplt.format(
                    s,
                    self.aam.shape_models[k].n_components,
                    self.aam.shape_models[k].n_global_parameters,
                    self.aam.appearance_models[k].n_components,
                )
            )
        scales_info_text = "\n".join(scales_info)

        cls_str = r"""{class_title}
 - Scales: {scales}
{scales_info}
    """.format(
            class_title=self.algorithms[0].__str__(),
            scales=self.scales,
            scales_info=scales_info_text,
        )
        return self.aam.__str__() + cls_str


class SupervisedDescentAAMFitter(SupervisedDescentFitter):
    r"""
    Class for training a multi-scale cascaded-regression Supervised Descent AAM
    fitter.

    Parameters
    ----------
    images : `list` of `menpo.image.Image`
        The `list` of training images.
    aam : :map:`AAM` or `subclass`
        The trained AAM model.
    group : `str` or ``None``, optional
        The landmark group that will be used to train the fitter. If ``None`` and
        the images only have a single landmark group, then that is the one
        that will be used. Note that all the training images need to have the
        specified landmark group.
    bounding_box_group_glob : `glob` or ``None``, optional
        Glob that defines the bounding boxes to be used for training. If
        ``None``, then the bounding boxes of the ground truth shapes are used.
    n_shape : `int` or `float` or `list` of those or ``None``, optional
        The number of shape components that will be used. If `int`, then it
        defines the exact number of active components. If `float`, then it
        defines the percentage of variance to keep. If `int` or `float`, then
        the provided value will be applied for all scales. If `list`, then it
        defines a value per scale. If ``None``, then all the available
        components will be used. Note that this simply sets the active
        components without trimming the unused ones. Also, the available
        components may have already been trimmed to `max_shape_components`
        during training.
    n_appearance : `int` or `float` or `list` of those or ``None``, optional
        The number of appearance components that will be used. If `int`, then it
        defines the exact number of active components. If `float`, then it
        defines the percentage of variance to keep. If `int` or `float`, then
        the provided value will be applied for all scales. If `list`, then it
        defines a value per scale. If ``None``, then all the available
        components will be used. Note that this simply sets the active
        components without trimming the unused ones. Also, the available
        components may have already been trimmed to `max_appearance_components`
        during training.
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    sd_algorithm_cls : `class`, optional
        The Supervised Descent algorithm to be used. The possible algorithms
        are:

        =================================== ============= =====================
        Class                               Features      Regression
        =================================== ============= =====================
        :map:`MeanTemplateNewton`           Mean Template :map:`IRLRegression`
        :map:`MeanTemplateGaussNewton`                    :map:`IIRLRegression`
        :map:`ProjectOutNewton`             Project-Out   :map:`IRLRegression`
        :map:`ProjectOutGaussNewton`                      :map:`IIRLRegression`
        :map:`AppearanceWeightsNewton`      App. Weights  :map:`IRLRegression`
        :map:`AppearanceWeightsGaussNewton`               :map:`IIRLRegression`
        =================================== ============= =====================
    n_iterations : `int` or `list` of `int`, optional
        The number of iterations (cascades) of each level. If `list`, it must
        specify a value per scale. If `int`, then it defines the total number of
        iterations (cascades) over all scales.
    n_perturbations : `int` or ``None``, optional
        The number of perturbations to be generated from the provided bounding
        boxes.
    perturb_from_gt_bounding_box : `callable`, optional
        The function that will be used to generate the perturbations.
    batch_size : `int` or ``None``, optional
        If an `int` is provided, then the training is performed in an
        incremental fashion on image batches of size equal to the provided
        value. If ``None``, then the training is performed directly on the
        all the images.
    verbose : `bool`, optional
        If ``True``, then the progress of training will be printed.
    """

    def __init__(
        self,
        images: Sequence[Any],
        aam: AAM,
        group: str | None = None,
        bounding_box_group_glob: str | None = None,
        n_shape: float | None = None,
        n_appearance: float | None = None,
        sampling: int | NDArray[Any] | Sequence[Any] | None = None,
        sd_algorithm_cls: Callable[..., BaseSupervisedDescentAlgorithm]
        | Sequence[Callable[..., BaseSupervisedDescentAlgorithm]] = ProjectOutNewton,
        n_iterations: int = 6,
        n_perturbations: int = 30,
        perturb_from_gt_bounding_box: Callable[
            ..., PointCloud
        ] = noisy_shape_from_bounding_box,
        batch_size: int | None = None,
        verbose: bool = False,
    ) -> None:
        # The fitter works on its own trimmed copy of the AAM: the one that was
        # given is not changed
        self.aam = checks.trimmed_copy(
            aam, shape_models=n_shape, appearance_models=n_appearance
        )
        self._sampling = checks.check_sampling(sampling, aam.n_scales)

        # patch_feature and patch_shape are not actually
        # used because they are fully defined by the AAM already. Therefore,
        # we just leave them as their 'defaults' because they won't be used.
        super(SupervisedDescentAAMFitter, self).__init__(
            images,
            group=group,
            bounding_box_group_glob=bounding_box_group_glob,
            reference_shape=self.aam.reference_shape,
            sd_algorithm_cls=sd_algorithm_cls,
            holistic_features=self.aam.holistic_features,
            diagonal=self.aam.diagonal,
            scales=self.aam.scales,
            n_iterations=n_iterations,
            n_perturbations=n_perturbations,
            perturb_from_gt_bounding_box=perturb_from_gt_bounding_box,
            batch_size=batch_size,
            verbose=verbose,
        )

    def _setup_algorithms(self) -> None:
        interfaces = self.aam.build_fitter_interfaces(self._sampling)
        self.algorithms = [
            self._sd_algorithm_cls[j](interface, n_iterations=self.n_iterations[j])
            for j, interface in enumerate(interfaces)
        ]

    def _fitter_result(
        self,
        image: Image,
        algorithm_results: Sequence[Any],
        affine_transforms: list[Affine],
        scale_transforms: Sequence[Any],
        gt_shape: PointCloud | None = None,
    ) -> MultiScaleParametricIterativeResult:
        r"""
        Function the creates the multi-scale fitting result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image that was fitted.
        algorithm_results : `list` of :map:`ParametricIterativeResult` or subclass
            The list of fitting result per scale.
        affine_transforms : `list` of `menpo.transform.Affine`
            The list of affine transforms per scale that are the inverses of the
            transformations introduced by the rescale wrt the reference shape as
            well as the feature extraction.
        scale_transforms : `list` of `menpo.shape.Scale`
            The list of inverse scaling transforms per scale.
        gt_shape : `menpo.shape.PointCloud`, optional
            The ground truth shape associated to the image.

        Returns
        -------
        fitting_result : :map:`MultiScaleParametricIterativeResult` or subclass
            The multi-scale fitting result containing the result of the fitting
            procedure.
        """
        return MultiScaleParametricIterativeResult(
            results=algorithm_results,
            scales=self.scales,
            affine_transforms=affine_transforms,
            scale_transforms=scale_transforms,
            image=image,
            gt_shape=gt_shape,
        )

    def warped_images(
        self, image: Image, shapes: list[PointCloud]
    ) -> list[Image] | list[NDArray[Any]]:
        r"""
        Given an input test image and a list of shapes, it warps the image
        into the shapes. This is useful for generating the warped images of a
        fitting procedure stored within a
        :map:`MultiScaleParametricIterativeResult`.

        Parameters
        ----------
        image : `menpo.image.Image` or `subclass`
            The input image to be warped.
        shapes : `list` of `menpo.shape.PointCloud`
            The list of shapes in which the image will be warped. The shapes
            are obtained during the iterations of a fitting procedure.

        Returns
        -------
        warped_images : `list` of `menpo.image.MaskedImage` or `ndarray`
            The warped images.
        """
        return self.algorithms[-1].interface.warped_images(image=image, shapes=shapes)

    def __str__(self) -> str:
        is_custom_perturb_func: bool | str = (
            self._perturb_from_gt_bounding_box != noisy_shape_from_bounding_box
        )
        if is_custom_perturb_func:
            is_custom_perturb_func = name_of_callable(
                self._perturb_from_gt_bounding_box
            )
        regressor_cls = self.algorithms[0]._regressor_cls

        # Compute scale info strings
        scales_info = []
        lvl_str_tmplt = r"""   - Scale {}
     - {} iterations"""
        for k, s in enumerate(self.scales):
            scales_info.append(lvl_str_tmplt.format(s, self.n_iterations[k]))
        scales_info_text = "\n".join(scales_info)

        cls_str = r"""Supervised Descent Method
 - Regression performed using the {reg_alg} algorithm
   - Regression class: {reg_cls}
 - Perturbations generated per shape: {n_perturbations}
 - Custom perturbation scheme used: {is_custom_perturb_func}
 - Scales: {scales}
{scales_info}
""".format(
            reg_alg=name_of_callable(self._sd_algorithm_cls[0]),
            reg_cls=name_of_callable(regressor_cls),
            n_perturbations=self.n_perturbations,
            is_custom_perturb_func=is_custom_perturb_func,
            scales=self.scales,
            scales_info=scales_info_text,
        )

        return self.aam.__str__() + cls_str


def holistic_sampling_from_scale(
    aam: AAM, scale: float = 0.35
) -> tuple[NDArray[Any], Image[np.bool_]]:
    r"""
    Function that generates a sampling reference mask given a scale value.

    Parameters
    ----------
    aam : :map:`AAM` or subclass
        The trained AAM.
    scale : `float`, optional
        The scale value.

    Returns
    -------
    true_positions : `ndarray` of `bool`
        The array that has ``True`` for the points of the reference shape that
        belong to the new mask.
    mask : `menpo.image.Image` of `bool`
        The mask: an image of one channel of bool pixels.
    """
    reference = aam.appearance_models[0].mean()
    assert isinstance(reference, MaskedImage)  # holistic appearance model
    scaled_reference = reference.rescale(scale)

    t = AlignmentUniformScale(
        scaled_reference.landmarks["source"], reference.landmarks["source"]
    )
    new_indices = np.require(
        np.round(t.apply(scaled_reference.mask.true_indices())), dtype=np.int64
    )

    modified_mask = deepcopy(reference.mask.pixels)
    modified_mask[:] = False
    modified_mask[:, new_indices[:, 0], new_indices[:, 1]] = True

    true_positions = np.nonzero(modified_mask[:, reference.mask.pixels[0]].ravel())[0]

    return true_positions, Image(modified_mask[0])


def holistic_sampling_from_step(
    aam: AAM, step: int = 8
) -> tuple[NDArray[Any], Image[np.bool_]]:
    r"""
    Function that generates a sampling reference mask given a sampling step.

    Parameters
    ----------
    aam : :map:`AAM` or subclass
        The trained AAM.
    step : `int`, optional
        The sampling step.

    Returns
    -------
    true_positions : `ndarray` of `bool`
        The array that has ``True`` for the points of the reference shape that
        belong to the new mask.
    mask : `menpo.image.Image` of `bool`
        The mask: an image of one channel of bool pixels.
    """
    reference = aam.appearance_models[0].mean()
    assert isinstance(reference, MaskedImage)  # holistic appearance model

    n_true_pixels = reference.n_true_pixels()
    true_positions = np.zeros(n_true_pixels, dtype=bool)
    sampling = range(0, n_true_pixels, step)
    true_positions[sampling] = True

    modified_mask = reference.mask.copy()
    new_indices = modified_mask.true_indices()[sampling, :]
    modified_mask.pixels[0, :] = False
    modified_mask.pixels[0, new_indices[:, 0], new_indices[:, 1]] = True

    return true_positions, modified_mask
