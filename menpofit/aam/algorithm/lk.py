from __future__ import annotations

from typing import Any, Generic, cast, TYPE_CHECKING

import numpy as np

from menpo.image import Image, MaskedImage
from menpo.shape import PointCloud
from menpo.feature import gradient as fast_gradient, no_op

from menpofit.differentiable import WarpT

from ..result import AAMAlgorithmResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from menpo.model.pca import PCAModel
    from menpo.transform.base import Transform
    from menpofit.differentiable import ParametricWarp
    from menpofit.modelinstance import OrthoPDM
    from menpofit.transform.modeldriven import (
        LinearOrthoMDTransform,
        ModelDrivenTransform,
    )
    from numpy.typing import NDArray

    # a sampling mask: the sub-sampling step, an explicit mask, or no sub-sampling
    Sampling = np.int64 | NDArray[Any] | None


def _solve_all_map(
    H: NDArray[Any],
    J: NDArray[Any],
    e: NDArray[Any],
    Ja_prior: NDArray[Any],
    c: NDArray[Any],
    Js_prior: NDArray[Any],
    p: NDArray[Any],
    m: int,
    n: int,
    K: NDArray[Any] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    return _solve_all_map_from_Je(H, J.T.dot(e), Ja_prior, c, Js_prior, p, m, n, K)


def _solve_all_map_from_Je(
    H: NDArray[Any],
    Je: NDArray[Any],
    Ja_prior: NDArray[Any],
    c: NDArray[Any],
    Js_prior: NDArray[Any],
    p: NDArray[Any],
    m: int,
    n: int,
    K: NDArray[Any] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    # the MAP solution, given the Hessian and the projection J^T e of the residual on the Jacobian; the prior is
    # on the parameters after the update, p + K dp (K the identity for an additive update)
    if n != H.shape[0] - m:
        # Bidirectional Compositional case
        Js_prior = np.hstack((Js_prior, Js_prior))
        p = np.hstack((p, p))
        K = None if K is None else _block_diagonal(K, K)
    H = H + np.diag(
        np.hstack((Ja_prior, np.zeros_like(Js_prior)))
    )  # not in place: the caller's may be kept
    H_ss, Je_s = _shape_prior_terms(Js_prior, p, K)
    H[m:, m:] += H_ss
    Je = Je + np.hstack((Ja_prior * c, Je_s))
    dq = -np.linalg.solve(H, Je)
    return dq[:m], dq[m:]


def _shape_prior_terms(
    J_prior: NDArray[Any], p: NDArray[Any], K: NDArray[Any] | None
) -> tuple[NDArray[Any], NDArray[Any]]:
    # the Hessian and gradient (at dp = 0) of the prior (p + K dp)^T diag(J_prior) (p + K dp) / 2
    if K is None:
        return np.diag(J_prior), J_prior * p
    KD = K.T * J_prior
    return KD.dot(K), KD.dot(p)


def _block_diagonal(A: NDArray[Any], B: NDArray[Any]) -> NDArray[Any]:
    out = np.zeros((A.shape[0] + B.shape[0], A.shape[1] + B.shape[1]))
    out[: A.shape[0], : A.shape[1]] = A
    out[A.shape[0] :, A.shape[1] :] = B
    return out


def _solve_all_ml(
    H: NDArray[Any], J: NDArray[Any], e: NDArray[Any], m: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    # compute ML solution
    dq = -np.linalg.solve(H, J.T.dot(e))
    return dq[:m], dq[m:]


# ----------- INTERFACES -----------
class LucasKanadeBaseInterface(Generic[WarpT]):
    r"""
    Base interface for Lucas-Kanade optimization of AAMs.

    Parameters
    ----------
    transform : `subclass` of :map:`DL` and :map:`DX`, optional
        A differential warp transform object, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.
    template : `menpo.image.Image` or subclass
        The image template (usually the mean of the AAM's appearance model).
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    """

    # set by the subclasses that fit an appearance model
    appearance_model: PCAModel

    def __init__(
        self,
        transform: WarpT,
        template: Image | MaskedImage,
        sampling: Sampling = None,
    ) -> None:
        self.transform = transform
        self.template = template
        self._build_sampling_mask(sampling)

    @property
    def _masked_template(self) -> MaskedImage:
        # the holistic interfaces warp into the template's mask
        assert isinstance(self.template, MaskedImage)
        return self.template

    def _build_sampling_mask(self, sampling: Sampling) -> None:
        n_true_pixels = self._masked_template.n_true_pixels()
        n_channels = self.template.n_channels
        n_parameters = self.transform.n_parameters

        sampling_mask = np.zeros(n_true_pixels, dtype=bool)

        sampled: range | NDArray[Any]
        if sampling is None:
            sampled = range(0, n_true_pixels, 1)
        elif isinstance(sampling, (int, np.integer)):
            sampled = range(0, n_true_pixels, int(sampling))
        else:
            sampled = sampling

        sampling_mask[sampled] = 1
        # the sampled pixels (of the template's true pixels), None for all of them
        self._sampled = None if sampling_mask.all() else np.flatnonzero(sampling_mask)

        # the template's mask, which the warped images and the appearance instances share: its true pixels (flat
        # indices) and which of them are on its boundary, where gradient() sets the gradient to 0
        mask = self._masked_template.mask.pixels[0]
        self._mask_pixels = mask.copy()
        self._true_flat = np.flatnonzero(mask)
        from scipy.ndimage import binary_erosion

        self._boundary_of_true = ~binary_erosion(mask)[mask]

        self.i_mask = np.nonzero(
            np.tile(sampling_mask[None, ...], (n_channels, 1)).flatten()
        )[0]
        # the flat indices into the pixels of an image in the template's mask of its vector at i_mask (the
        # channels one after the other, as as_vector gives them)
        n_template_pixels = int(np.prod(self._mask_pixels.shape))
        all_true_flat = (
            np.arange(n_channels)[:, None] * n_template_pixels + self._true_flat[None]
        ).ravel()
        self._i_flat = all_true_flat[self.i_mask]
        # where the template's true pixels are: what a warp maps to the input image
        self._true_points = self._masked_template.mask.true_indices()
        self.dW_dp_mask = np.nonzero(
            np.tile(sampling_mask[None, ..., None], (2, 1, n_parameters))
        )
        self.nabla_mask = np.nonzero(
            np.tile(sampling_mask[None, None, ...], (2, n_channels, 1))
        )
        self.nabla2_mask = np.nonzero(
            np.tile(sampling_mask[None, None, None, ...], (2, 2, n_channels, 1))
        )

    @property
    def shape_model(self) -> PCAModel[PointCloud]:
        r"""
        Returns the shape model of the transform: of the PDM that a model driven
        transform wraps, or of the PDM itself.

        :type: `menpo.model.PCAModel`
        """
        from menpofit.modelinstance import OrthoPDM
        from menpofit.transform.modeldriven import OrthoMDTransform

        transform = self.transform
        if isinstance(transform, OrthoMDTransform):
            # the holistic interfaces
            return transform.pdm.model
        elif isinstance(transform, OrthoPDM):
            # the patch interfaces, and the linear ones (a LinearOrthoMDTransform is an OrthoPDM)
            return transform.model
        raise TypeError(
            "{} has no shape model: the interfaces drive an OrthoMDTransform, "
            "a LinearOrthoMDTransform or an OrthoPDM".format(type(transform).__name__)
        )

    @property
    def n(self) -> int:
        r"""
        Returns the number of components of the model driven transform.

        :type: `int`
        """
        return self.transform.n_parameters

    @property
    def true_indices(self) -> NDArray[Any]:
        r"""
        Returns the number pixels within the template's mask.

        :type: `int`
        """
        return self._masked_template.mask.true_indices()

    def warp_jacobian(self) -> NDArray[Any]:
        r"""
        Computes the ward jacobian.

        :type: ``(n_dims, n_pixels, n_params)`` `ndarray`
        """
        dW_dp = np.rollaxis(self.transform.d_dp(self.true_indices), -1)
        return dW_dp[self.dW_dp_mask].reshape((dW_dp.shape[0], -1, dW_dp.shape[2]))

    def compose_warp(self, dp: NDArray[Any], inverse: bool) -> None:
        r"""
        Composes the warp with the increment, or with its inverse, to first
        order: the increment's warp is that of the shape model about its rest
        shape, where the algorithms linearise the warp (see
        :meth:`menpofit.transform.ModelDrivenTransform.compose_after_from_vector_inplace`).

        Parameters
        ----------
        dp : ``(n_params,)`` `ndarray`
            The increment of the parameters.
        inverse : `bool`
            Whether to compose with the inverse of the increment's warp (the
            inverse compositional algorithms).
        """
        cast("ModelDrivenTransform", self.transform).compose_after_from_vector_inplace(
            -dp if inverse else dp
        )

    def parameter_jacobian(self, inverse: bool) -> NDArray[Any]:
        r"""
        The first order change of the parameters per unit of the increment
        that :meth:`compose_warp` composes with: the parameters after the update
        are ``p + K dp``.

        Parameters
        ----------
        inverse : `bool`
            Whether the warp is composed with the inverse of the increment.

        Returns
        -------
        K : ``(n_params, n_params)`` `ndarray`
        """
        Jp = cast("ModelDrivenTransform", self.transform).Jp()
        return -Jp if inverse else Jp

    def jacobian_gram(self, J: NDArray[Any]) -> NDArray[Any]:
        r"""
        ``J^T J`` of steepest descent images ``J``.
        """
        return J.T.dot(J)

    def left_product(self, L: NDArray[Any], J: NDArray[Any]) -> NDArray[Any]:
        r"""
        ``L J`` of a matrix ``L`` (``m x n_pixels``) and steepest descent images
        ``J``.
        """
        return L.dot(J)

    def _appearance_component_image(
        self, mean: Image, component: NDArray[Any]
    ) -> Image | None:
        # A component of the appearance model as an image of the mean's kind, zero outside the template's mask:
        # the appearance instance is the mean plus the weighted components. None if the mean is not in the
        # template's mask.
        true_flat = getattr(self, "_true_flat", None)
        if (
            true_flat is None
            or not isinstance(mean, MaskedImage)
            or not np.array_equal(mean.mask.pixels[0], self._mask_pixels)
        ):
            return None
        n_channels = mean.n_channels
        pixels = np.zeros_like(mean.pixels)
        pixels.reshape(n_channels, -1)[:, true_flat] = component.reshape(n_channels, -1)
        return MaskedImage(pixels, mask=mean.mask, copy=False)

    def _left_products_with_steepest_descent_images(
        self, L: NDArray[Any], nablas: NDArray[Any], dW_dp: NDArray[Any]
    ) -> NDArray[Any]:
        # L (m x n_pixels) times the steepest descent images of each gradient of nablas: (len(nablas), m, n_params)
        return np.stack(
            [L.dot(self.steepest_descent_images(nabla, dW_dp)) for nabla in nablas]
        )

    def masked_vector(self, image: Image) -> NDArray[Any]:
        r"""
        The vectorized image at the sampled pixels of the template's mask:
        ``image.as_vector()[self.i_mask]``, in one step for an image in the
        template's mask.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image, a warped image or an appearance instance.

        Returns
        -------
        vector : ``(n_channels * n_sampled_pixels,)`` `ndarray`
            The sampled pixels of each channel, one channel after the other.
        """
        i_flat = getattr(self, "_i_flat", None)
        if (
            i_flat is not None
            and isinstance(image, MaskedImage)
            and np.array_equal(image.mask.pixels[0], self._mask_pixels)
        ):
            return image.pixels.reshape(-1)[i_flat]
        return image.as_vector()[self.i_mask]

    def warp(self, image: Image) -> Image:
        r"""
        Warps an image into the template's mask.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image to be warped.

        Returns
        -------
        warped_image : `menpo.image.Image` or subclass
            The warped image.
        """
        if image.n_dims == 2 and image.pixels.dtype != bool:
            # as warp_to_mask does, without finding the template's true pixels each time (a piecewise affine warp
            # caches where they are in its triangles, so this is one product with its target)
            sampled = image.sample(
                cast("Transform", self.transform).apply(self._true_points)
            )
            sampled[np.isnan(sampled)] = 0
            mask = self._masked_template.mask
            pixels = np.zeros((image.n_channels,) + mask.shape)
            pixels.reshape(image.n_channels, -1)[:, self._true_flat] = sampled
            warped = MaskedImage(pixels, copy=False, mask=mask)
            if hasattr(image, "path"):
                warped.path = image.path
            return warped
        # the transform is a model-driven warp (a `Transform` at runtime)
        return image.warp_to_mask(
            self._masked_template.mask,
            cast("Transform", self.transform),
            warp_landmarks=False,
        )

    def warped_images(self, image: Image, shapes: list[PointCloud]) -> list[Image]:
        r"""
        Given an input test image and a list of shapes, it warps the image
        into the shapes. This is useful for generating the warped images of a
        fitting procedure.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image to be warped.
        shapes : `list` of `menpo.shape.PointCloud`
            The list of shapes in which the image will be warped. The shapes
            are obtained during the iterations of a fitting procedure.

        Returns
        -------
        warped_images : `list` of `menpo.image.MaskedImage`
            The warped images.
        """
        warped_images = []
        for s in shapes:
            self.transform.set_target(s)
            warped_images.append(self.warp(image))
        return warped_images

    def gradient(self, image: Image) -> NDArray[Any]:
        r"""
        Computes the gradient of an image and vectorizes it.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image.

        Returns
        -------
        gradient : ``(2, n_channels, n_pixels)`` `ndarray`
            The vectorized gradients of the image.
        """
        if isinstance(image, MaskedImage) and np.array_equal(
            image.mask.pixels[0], self._mask_pixels
        ):
            # in the template's mask: the gradient of the pixels, at the true pixels, 0 on the mask's boundary (as
            # set_boundary_pixels gives), without building the masked images
            g = fast_gradient(image.pixels)
            g = g.reshape(g.shape[0], -1)[:, self._true_flat]
            g[:, self._boundary_of_true] = 0
            return g.reshape((2, image.n_channels, -1))
        nabla = fast_gradient(image)
        assert isinstance(nabla, MaskedImage)  # the gradient of a masked image
        nabla = nabla.set_boundary_pixels()
        return nabla.as_vector().reshape((2, image.n_channels, -1))

    def steepest_descent_images(
        self, nabla: NDArray[Any], dW_dp: NDArray[Any]
    ) -> NDArray[Any]:
        r"""
        Computes the steepest descent images, i.e. the product of the gradient
        and the warp jacobian.

        Parameters
        ----------
        nabla : ``(2, n_channels, n_pixels)`` `ndarray`
            The image gradient in vectorized form.
        dW_dp : ``(n_dims, n_pixels, n_params)`` `ndarray`
            The warp jacobian.

        Returns
        -------
        steepest_descent_images : ``(n_channels * n_pixels, n_params)`` `ndarray`
            The computed steepest descent images.
        """
        # the sampled pixels of the gradient
        # nabla: n_dims x n_channels x n_pixels
        if self._sampled is not None:
            nabla = nabla[:, :, self._sampled]
        # compute steepest descent images, summing over the dimensions
        # nabla: n_dims x n_channels x n_pixels
        # warp_jacobian: n_dims x            x n_pixels x n_params
        # sdi:            n_channels x n_pixels x n_params
        sdi = nabla[0][..., None] * dW_dp[0][None]
        for d in range(1, len(nabla)):
            sdi += nabla[d][..., None] * dW_dp[d][None]
        # reshape steepest descent images
        # sdi: (n_channels x n_pixels) x n_params
        return sdi.reshape((-1, sdi.shape[2]))

    @classmethod
    def solve_shape_map(
        cls,
        H: NDArray[Any],
        J: NDArray[Any],
        e: NDArray[Any],
        J_prior: NDArray[Any],
        p: NDArray[Any],
        K: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        r"""
        Computes and returns the MAP solution.

        Parameters
        ----------
        H : ``(n_params, n_params)`` `ndarray`
            The Hessian matrix.
        J : ``(n_channels * n_pixels, n_params)`` `ndarray`
            The jacobian matrix (i.e. steepest descent images).
        e : ``(n_channels * n_pixels, )`` `ndarray`
            The residual (i.e. error image).
        J_prior : ``(n_params, n_params)`` `ndarray`
            The prior on the shape model.
        p : ``(n_params, )`` `ndarray`
            The current estimation of the shape parameters.
        K : ``(n_params, n_params)`` `ndarray` or ``None``, optional
            The first order change of the parameters per unit of the increment
            (``None`` for the identity, an additive update): the prior is on
            the parameters after the update, ``p + K dp``.

        Returns
        -------
        params : ``(n_params, )`` `ndarray`
            The MAP solution.
        """
        return cls._map_solution(H, J.T.dot(e), J_prior, p, K)

    @staticmethod
    def _map_solution(
        H: NDArray[Any],
        Je: NDArray[Any],
        J_prior: NDArray[Any],
        p: NDArray[Any],
        K: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        # the MAP solution, given the Hessian and the projection J^T e of the residual on the Jacobian; the prior is
        # on the parameters after the update, p + K dp (K the identity for an additive update)
        if p.shape[0] != H.shape[0]:
            # Bidirectional Compositional case
            J_prior = np.hstack((J_prior, J_prior))
            p = np.hstack((p, p))
            K = None if K is None else _block_diagonal(K, K)
        H_prior, Je_prior = _shape_prior_terms(J_prior, p, K)
        # not in place: a precomputed Hessian is passed (project-out and ATM inverse compositional)
        return -np.linalg.solve(H + H_prior, Je + Je_prior)

    @classmethod
    def solve_shape_ml(
        cls, H: NDArray[Any], J: NDArray[Any], e: NDArray[Any]
    ) -> NDArray[Any]:
        r"""
        Computes and returns the ML solution.

        Parameters
        ----------
        H : ``(n_params, n_params)`` `ndarray`
            The Hessian matrix.
        J : ``(n_channels * n_pixels, n_params)`` `ndarray`
            The jacobian matrix (i.e. steepest descent images).
        e : ``(n_channels * n_pixels, )`` `ndarray`
            The residual (i.e. error image).

        Returns
        -------
        params : ``(n_params, )`` `ndarray`
            The ML solution.
        """
        # compute and return ML solution
        return -np.linalg.solve(H, J.T.dot(e))

    @property
    def m(self) -> int:
        r"""
        Returns the number of active components of the appearance model.

        :type: `int`
        """
        return self.appearance_model.n_components

    def solve_all_map(
        self,
        H: NDArray[Any],
        J: NDArray[Any],
        e: NDArray[Any],
        Ja_prior: NDArray[Any],
        c: NDArray[Any],
        Js_prior: NDArray[Any],
        p: NDArray[Any],
        K: NDArray[Any] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Computes and returns the MAP solution.

        Parameters
        ----------
        H : ``(n_params, n_params)`` `ndarray`
            The Hessian matrix.
        J : ``(n_channels * n_pixels, n_params)`` `ndarray`
            The jacobian matrix (i.e. steepest descent images).
        e : ``(n_channels * n_pixels, )`` `ndarray`
            The residual (i.e. error image).
        Ja_prior : ``(n_app_params, n_app_params)`` `ndarray`
            The prior on the appearance model.
        c : ``(n_app_params, )`` `ndarray`
            The current estimation of the appearance parameters.
        Js_prior : ``(n_sha_params, n_sha_params)`` `ndarray`
            The prior on the shape model.
        p : ``(n_sha_params, )`` `ndarray`
            The current estimation of the shape parameters.

        Returns
        -------
        sha_params : ``(n_sha_params, )`` `ndarray`
            The MAP solution for the shape parameters.
        app_params : ``(n_app_params, )`` `ndarray`
            The MAP solution for the appearance parameters.
        """
        return _solve_all_map(H, J, e, Ja_prior, c, Js_prior, p, self.m, self.n, K)

    def solve_all_ml(
        self, H: NDArray[Any], J: NDArray[Any], e: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Computes and returns the ML solution.

        Parameters
        ----------
        H : ``(n_params, n_params)`` `ndarray`
            The Hessian matrix.
        J : ``(n_channels * n_pixels, n_params)`` `ndarray`
            The jacobian matrix (i.e. steepest descent images).
        e : ``(n_channels * n_pixels, )`` `ndarray`
            The residual (i.e. error image).

        Returns
        -------
        sha_params : ``(n_sha_params, )`` `ndarray`
            The MAP solution for the shape parameters.
        app_params : ``(n_app_params, )`` `ndarray`
            The MAP solution for the appearance parameters.
        """
        return _solve_all_ml(H, J, e, self.m)

    def algorithm_result(
        self,
        image: Image,
        shapes: list[PointCloud],
        shape_parameters: list[NDArray[Any]],
        appearance_parameters: list[NDArray[Any]] | None = None,
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
        costs: list[float] | None = None,
    ) -> AAMAlgorithmResult:
        r"""
        Returns an AAM iterative optimization result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image on which the optimization is applied.
        shapes : `list` of `menpo.shape.PointCloud`
            The `list` of shapes per iteration.
        shape_parameters : `list` of `ndarray`
            The `list` of shape parameters per iteration.
        appearance_parameters : `list` of `ndarray` or ``None``, optional
            The `list` of appearance parameters per iteration. If ``None``,
            then it is assumed that the optimization did not solve for the
            appearance parameters.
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
        result : :map:`AAMAlgorithmResult`
            The optimization result object.
        """
        return AAMAlgorithmResult(
            shapes=shapes,
            shape_parameters=shape_parameters,
            appearance_parameters=appearance_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


class LucasKanadeStandardInterface(LucasKanadeBaseInterface[WarpT]):
    r"""
    Interface for Lucas-Kanade optimization of standard AAMs. Suitable for
    `menpofit.aam.HolisticAAM`.

    Parameters
    ----------
    appearance_model : `menpo.model.PCAModel` or subclass
        The appearance PCA model of the AAM.
    transform : `subclass` of :map:`DL` and :map:`DX`, optional
        A differential warp transform object, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.
    template : `menpo.image.Image` or subclass
        The image template (usually the mean of the AAM's appearance model).
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    """

    appearance_model: PCAModel[MaskedImage]

    def __init__(
        self,
        appearance_model: PCAModel[MaskedImage],
        transform: WarpT,
        template: MaskedImage,
        sampling: Sampling = None,
    ) -> None:
        super(LucasKanadeStandardInterface, self).__init__(
            transform, template, sampling=sampling
        )
        self.appearance_model = appearance_model


class LucasKanadeLinearInterface(
    LucasKanadeStandardInterface["LinearOrthoMDTransform"]
):
    r"""
    Interface for Lucas-Kanade optimization of linear AAMs. Suitable for
    `menpofit.aam.LinearAAM` and `menpofit.aam.LinearMaskedAAM`.
    """

    def compose_warp(self, dp: NDArray[Any], inverse: bool) -> None:
        r"""
        Updates the parameters additively: a linear AAM's shape model gives the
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

    def algorithm_result(
        self,
        image: Image,
        shapes: list[PointCloud],
        shape_parameters: list[NDArray[Any]],
        appearance_parameters: list[NDArray[Any]] | None = None,
        initial_shape: PointCloud | None = None,
        gt_shape: PointCloud | None = None,
        costs: list[float] | None = None,
    ) -> AAMAlgorithmResult:
        r"""
        Returns an AAM iterative optimization result object.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The image on which the optimization is applied.
        shapes : `list` of `menpo.shape.PointCloud`
            The `list` of sparse shapes per iteration.
        shape_parameters : `list` of `ndarray`
            The `list` of shape parameters per iteration.
        appearance_parameters : `list` of `ndarray` or ``None``, optional
            The `list` of appearance parameters per iteration. If ``None``,
            then it is assumed that the optimization did not solve for the
            appearance parameters.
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
        result : :map:`AAMAlgorithmResult`
            The optimization result object.
        """
        # TODO: Separate result for linear AAMs that stores both the sparse
        #       and dense shapes per iteration (@patricksnape will fix this)
        # This means that the linear AAM will only store the sparse shapes
        shapes = [self.transform.from_vector(p).sparse_target for p in shape_parameters]
        return AAMAlgorithmResult(
            shapes=shapes,
            shape_parameters=shape_parameters,
            appearance_parameters=appearance_parameters,
            initial_shape=initial_shape,
            image=image,
            gt_shape=gt_shape,
            costs=costs,
        )


class LucasKanadePatchBaseInterface(LucasKanadeBaseInterface["OrthoPDM"]):
    r"""
    Base interface for Lucas-Kanade optimization of patch-based AAMs.

    Parameters
    ----------
    transform : `subclass` of :map:`DL` and :map:`DX`, optional
        A differential warp transform object, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.
    template : `menpo.image.Image` or subclass
        The image template (usually the mean of the AAM's appearance model).
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    patch_shape : (`int`, `int`), optional
        The patch shape.
    patch_normalisation : `closure`, optional
        A method for normalizing the values of the extracted patches.
    """

    def __init__(
        self,
        transform: OrthoPDM,
        template: Image,
        sampling: Sampling = None,
        patch_shape: tuple[int, int] = (17, 17),
        patch_normalisation: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
    ) -> None:
        self.patch_shape = patch_shape
        self.patch_normalisation = patch_normalisation
        # the steepest descent images this interface made last, their gradient and their warp Jacobian (see
        # _structure_of)
        self._last_sdi: tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None = None

        super(LucasKanadePatchBaseInterface, self).__init__(
            transform, template, sampling=sampling
        )
        # the shape model's Jacobian at rest (the transform is built at rest), where the algorithms linearise
        # the landmarks: (n_points, n_params, n_dims)
        self._rest_d_dp = self.transform.d_dp(None)

    def _build_sampling_mask(self, sampling: Sampling) -> None:
        # the patch sampling is always a boolean patch-shaped mask
        patch_sampling: NDArray[Any]
        if sampling is None:
            patch_sampling = np.ones(self.patch_shape, dtype=bool)
        else:
            assert isinstance(sampling, np.ndarray)
            patch_sampling = sampling

        image_shape = self.template.pixels.shape
        image_mask = np.tile(
            patch_sampling[None, None, None, ...], image_shape[:3] + (1, 1)
        )
        # whether every pixel of a patch is sampled (no indexing through the masks then)
        self._all_sampled = bool(patch_sampling.all())
        self.i_mask = np.nonzero(image_mask.flatten())[0]
        self.gradient_mask = np.nonzero(
            np.tile(image_mask[None, ...], (2, 1, 1, 1, 1, 1))
        )
        self.gradient2_mask = np.nonzero(
            np.tile(image_mask[None, None, ...], (2, 2, 1, 1, 1, 1, 1))
        )

    def warp_jacobian(self) -> NDArray[Any]:
        r"""
        Computes the ward jacobian.

        :type: ``(n_dims, n_pixels, n_params)`` `ndarray`
        """
        return np.rollaxis(self.transform.d_dp(None), -1)

    def compose_warp(self, dp: NDArray[Any], inverse: bool) -> None:
        r"""
        Composes the landmarks with the increment, or with its inverse, to
        first order. The patches are sampled about the landmarks in the image's
        frame, so the algorithms linearise the landmarks' displacement as the
        shape model's Jacobian at rest times the increment: the landmarks move
        by that, and the shape model is fitted to them.

        Parameters
        ----------
        dp : ``(n_params,)`` `ndarray`
            The increment of the parameters.
        inverse : `bool`
            Whether to compose with the inverse of the increment (the inverse
            compositional algorithms).
        """
        displacement = np.einsum(
            "ipk, p -> ik", self._rest_d_dp, -dp if inverse else dp
        )
        self.transform.set_target(
            PointCloud(self.transform.target.points + displacement)
        )

    def parameter_jacobian(self, inverse: bool) -> NDArray[Any]:
        r"""
        The first order change of the parameters per unit of the increment
        that :meth:`compose_warp` composes with: the least squares fit of the
        shape model's Jacobian at the current parameters to the landmarks'
        displacement. The parameters after the update are ``p + K dp``.

        Parameters
        ----------
        inverse : `bool`
            Whether the landmarks move by the inverse of the increment.

        Returns
        -------
        K : ``(n_params, n_params)`` `ndarray`
        """
        dX_dp = self.transform.d_dp(None)
        n_params = dX_dp.shape[1]
        K = np.linalg.lstsq(
            dX_dp.transpose(0, 2, 1).reshape(-1, n_params),
            self._rest_d_dp.transpose(0, 2, 1).reshape(-1, n_params),
            rcond=None,
        )[0]
        return -K if inverse else K

    def warp(self, image: Image) -> Image:
        r"""
        Extracts the patches from the given image. This is basically
        equivalent to warping an image within a Holistic AAM.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image.

        Returns
        -------
        patches_image : `menpo.image.Image`
            The image patches.
        """
        parts = image.extract_patches(
            self.transform.target, patch_shape=self.patch_shape, as_single_array=True
        )
        assert isinstance(parts, np.ndarray)  # as_single_array=True
        parts = self.patch_normalisation(parts)
        return Image(parts, copy=False)

    def warped_images(  # type: ignore[override]  # patches are returned as arrays  # ty: ignore[incompatible-method-override]
        self, image: Image, shapes: list[PointCloud]
    ) -> list[NDArray[Any]]:
        r"""
        Given an input test image and a list of shapes, it warps the image
        into the shapes. This is useful for generating the warped images of a
        fitting procedure.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image to be warped.
        shapes : `list` of `menpo.shape.PointCloud`
            The list of shapes in which the image will be warped. The shapes
            are obtained during the iterations of a fitting procedure.

        Returns
        -------
        warped_images : `list` of `ndarray`
            The warped images.
        """
        warped_images: list[NDArray[Any]] = []
        for s in shapes:
            self.transform.set_target(s)
            warped_images.append(self.warp(image).pixels)
        return warped_images

    def gradient(self, image: Image) -> NDArray[Any]:
        r"""
        Computes the gradient of a patch-based image and vectorizes it.

        Parameters
        ----------
        image : `menpo.image.Image` or subclass
            The input image.

        Returns
        -------
        gradient : ``(2, n_patches, 1, patch_shape, n_pixels)`` `ndarray`
            The vectorized gradients of the image.
        """
        pixels = image.pixels
        # the gradient of every patch within it (not between the parts): each patch a channel, the y gradients of
        # all the patches then the x gradients
        nabla = fast_gradient(pixels.reshape((-1,) + self.patch_shape))
        assert isinstance(nabla, np.ndarray)  # an array in gives an array out
        return nabla.reshape((2,) + pixels.shape)

    def _structure_of(
        self, J: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]] | None:
        # the gradient (dims x parts x pixels of a part) and warp Jacobian (dims x parts x params) of steepest
        # descent images this interface made last, if J is those
        last = self._last_sdi
        if last is None or last[0] is not J:
            return None
        return last[1], last[2]

    def jacobian_gram(self, J: NDArray[Any]) -> NDArray[Any]:
        r"""
        ``J^T J`` of steepest descent images ``J``. For those this interface
        made, from their gradient: the warp Jacobian is the same for every pixel
        of a patch, so ``J^T J`` is
        ``sum_{part, d, e} (sum_pixel g_d g_e) dW_d[part]^T dW_e[part]``.
        """
        structure = self._structure_of(J)
        if structure is None:
            return J.T.dot(J)
        G, dW_dp = structure
        S = np.einsum("djq,ejq->dej", G, G)
        H = np.zeros((dW_dp.shape[2], dW_dp.shape[2]))
        for d in range(len(G)):
            for e in range(len(G)):
                H += (dW_dp[d] * S[d, e][:, None]).T.dot(dW_dp[e])
        return H

    def left_product(self, L: NDArray[Any], J: NDArray[Any]) -> NDArray[Any]:
        r"""
        ``L J`` of a matrix ``L`` (``m x n_pixels``) and steepest descent images
        ``J``. For those this interface made, from their gradient:
        ``sum_{part, d} (sum_pixel L g_d) dW_d[part]``, a product per part.
        """
        structure = self._structure_of(J)
        if structure is None or not L.flags["C_CONTIGUOUS"]:
            return L.dot(J)
        G, dW_dp = structure
        n_dims, n_parts, n_params = dW_dp.shape
        L_parts = L.reshape(L.shape[0], n_parts, -1)
        # C[part, i, d] = sum_pixel L[i, (part, pixel)] G[d, part, pixel]
        C = np.matmul(L_parts.transpose(1, 0, 2), G.transpose(1, 2, 0))
        return np.tensordot(C, dW_dp, axes=([0, 2], [1, 0]))

    def _appearance_component_image(
        self, mean: Image, component: NDArray[Any]
    ) -> Image | None:
        # a component of the appearance model as an image of patches, as the mean is
        if mean.pixels.size != component.size:
            return None
        return Image(component.reshape(mean.pixels.shape), copy=False)

    def _left_products_with_steepest_descent_images(
        self, L: NDArray[Any], nablas: NDArray[Any], dW_dp: NDArray[Any]
    ) -> NDArray[Any]:
        # The warp Jacobian is the same for every pixel of a patch, so L J for the steepest descent images
        # J[(part, pixel), p] = sum_d nabla[d, part, pixel] dW_dp[d, part, p] is
        # sum_{part, d} (sum_pixel L[i, (part, pixel)] nabla[d, part, pixel]) dW_dp[d, part, p]: a product per
        # part of L with the gradients, and a small one with the warp Jacobian, instead of L with each J.
        if not self._all_sampled:
            return super()._left_products_with_steepest_descent_images(L, nablas, dW_dp)
        n_dims, n_parts, n_params = dW_dp.shape
        K, m = len(nablas), L.shape[0]
        G = nablas.reshape(K, n_dims, n_parts, -1)
        L_parts = L.reshape(m, n_parts, -1)
        C = np.empty((K, m, n_dims, n_parts))
        for part in range(n_parts):
            C[:, :, :, part] = np.matmul(
                G[:, :, part, :], L_parts[:, part, :].T
            ).transpose(0, 2, 1)
        return C.reshape(K, m, n_dims * n_parts).dot(
            dW_dp.reshape(n_dims * n_parts, n_params)
        )

    def steepest_descent_images(
        self, nabla: NDArray[Any], dW_dp: NDArray[Any]
    ) -> NDArray[Any]:
        r"""
        Computes the steepest descent images, i.e. the product of the gradient
        and the warp jacobian.

        Parameters
        ----------
        nabla : ``(2, n_patches, 1, patch_shape)`` `ndarray`
            The image gradient in vectorized form.
        dW_dp : ``(2, n_patches, 1, patch_shape, n_params)`` `ndarray`
            The warp jacobian.

        Returns
        -------
        steepest_descent_images : ``(n_channels * n_patches, n_params)`` `ndarray`
            The computed steepest descent images.
        """
        # the sampled pixels of each patch
        # nabla: dims x parts x off x ch x (h x w)
        if self._all_sampled:
            nabla = nabla.reshape(nabla.shape[:-2] + (-1,))
        else:
            nabla = nabla[self.gradient_mask].reshape(nabla.shape[:-2] + (-1,))
        # compute steepest descent images, summing over the dimensions
        # nabla: dims x parts x off x ch x (h x w)
        # ds_dp:    dims x parts x                             x params
        # sdi:             parts x off x ch x (h x w) x params
        sdi = nabla[0][..., None] * dW_dp[0][:, None, None, None, :]
        for d in range(1, len(nabla)):
            sdi += nabla[d][..., None] * dW_dp[d][:, None, None, None, :]

        # reshape steepest descent images
        # sdi: (parts x offsets x ch x w x h) x params
        J = sdi.reshape((-1, sdi.shape[-1]))
        if self._all_sampled:
            # the gradient these are made of, for the products of jacobian_gram and left_product
            self._last_sdi = (
                J,
                nabla.reshape(dW_dp.shape[0], dW_dp.shape[1], -1),
                dW_dp,
            )
        return J


class LucasKanadePatchInterface(LucasKanadePatchBaseInterface):
    r"""
    Interface for Lucas-Kanade optimization of patch-based AAMs. Suitable for
    `menpofit.aam.PatchAAM`.

    Parameters
    ----------
    appearance_model : `menpo.model.PCAModel` or subclass
        The appearance PCA model of the patch-based AAM.
    transform : `subclass` of :map:`DL` and :map:`DX`, optional
        A differential warp transform object, e.g.
        :map:`DifferentiablePiecewiseAffine` or
        :map:`DifferentiableThinPlateSplines`.
    template : `menpo.image.Image` or subclass
        The image template (usually the mean of the AAM's appearance model).
    sampling : `list` of `int` or `ndarray` or ``None``
        It defines a sampling mask per scale. If `int`, then it defines the
        sub-sampling step of the sampling mask. If `ndarray`, then it explicitly
        defines the sampling mask. If ``None``, then no sub-sampling is applied.
    patch_shape : (`int`, `int`), optional
        The patch shape.
    patch_normalisation : `closure`, optional
        A method for normalizing the values of the extracted patches.
    """

    appearance_model: PCAModel[Image]

    def __init__(
        self,
        appearance_model: PCAModel[Image],
        transform: OrthoPDM,
        template: Image,
        sampling: Sampling = None,
        patch_shape: tuple[int, int] = (17, 17),
        patch_normalisation: Callable[[NDArray[Any]], NDArray[Any]] = no_op,
    ) -> None:
        self.appearance_model = appearance_model
        super(LucasKanadePatchInterface, self).__init__(
            transform,
            template,
            patch_shape=patch_shape,
            patch_normalisation=patch_normalisation,
            sampling=sampling,
        )


# ----------- ALGORITHMS -----------
class LucasKanade(object):
    r"""
    Abstract class for a Lucas-Kanade optimization algorithm.

    Parameters
    ----------
    aam_interface : The AAM interface class. Existing interfaces include:

        ============================== =============================
        'LucasKanadeStandardInterface' Suitable for holistic AAMs
        'LucasKanadeLinearInterface'   Suitable for linear AAMs
        'LucasKanadePatchInterface'    Suitable for patch-based AAMs
        ============================== =============================

    eps : `float`, optional
        Value for checking the convergence of the optimization.
    prior_weight : `float` or ``None``, optional
        The weight :math:`s^2` of the shape and appearance priors of MAP inference, relative to the sum of squared
        residuals: the cost is :math:`\|r\|^2 + s^2 p^T \Lambda_s^{-1} p + s^2 c^T \Lambda_a^{-1} c`. It is the
        residual variance of an unseen image, tempered for the correlation of its pixels; the AAM fitters take it
        from the AAM's held-out residual (:meth:`HeldOutResidual.tempered_variance`). If ``None``, the appearance
        model's noise variance, which is the training images' residual variance, so the priors are weaker than
        they should be.
    """

    def __init__(
        self,
        aam_interface: LucasKanadeBaseInterface,
        eps: float = 10**-5,
        prior_weight: float | None = None,
    ) -> None:
        self.eps = eps
        self.interface = aam_interface
        self.prior_weight = prior_weight
        self._precompute()

    @property
    def appearance_model(self) -> PCAModel:
        r"""
        Returns the appearance model of the AAM.

        :type: `menpo.model.PCAModel`
        """
        return self.interface.appearance_model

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
    def template(self) -> Image:
        r"""
        Returns the template of the AAM (usually the mean of the appearance
        model).

        :type: `menpo.image.Image` or subclass
        """
        return self.interface.template

    def _precompute(self) -> None:
        # grab number of shape and appearance parameters
        self.n = self.transform.n_parameters
        self.m = self.appearance_model.n_components

        # grab appearance model components
        self.A = self.appearance_model.components
        # mask them
        self.A_m = self.A.T[self.interface.i_mask, :]
        # compute their pseudoinverse
        self.pinv_A_m = np.linalg.pinv(self.A_m)
        # and their Gram matrix
        self.G_m = self.A_m.T.dot(self.A_m)
        # and their transpose, contiguous (for the products with the steepest descent images)
        self.A_m_T = np.ascontiguousarray(self.A_m.T)

        # grab appearance model mean
        a_bar = self.appearance_model.mean()
        assert isinstance(a_bar, Image)
        self.a_bar = a_bar
        # vectorize it and mask it
        self.a_bar_m = self.interface.masked_vector(self.a_bar)

        # compute warp jacobian
        self.dW_dp = self.interface.warp_jacobian()

        # the priors' weight, relative to the sum of squared residuals
        s2 = (
            self.appearance_model.noise_variance()
            if self.prior_weight is None
            else self.prior_weight
        )
        # compute shape model prior
        L = self.interface.shape_model.eigenvalues
        # no prior on the global (similarity) parameters, which place the shape in the image (as the CLMs have)
        self.s2_inv_L = np.hstack((np.zeros(self.n - len(L)), s2 / L))
        # compute appearance model prior
        S = self.appearance_model.eigenvalues
        self.s2_inv_S = s2 / S

    def _projected_out_hessian_and_Je(
        self, J_m: NDArray[Any], e_m: NDArray[Any], M: NDArray[Any] | None = None
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        # J^T Q J and J^T Q e, with Q = I - A A^+: as A A^+ is the orthogonal projection onto the bases,
        # J^T A A^+ x = (A^+ J)^T (A^T A) (A^+ x). M is A^+ J, if it is known
        if M is None:
            M = self.interface.left_product(self.pinv_A_m, J_m)
        GM = self.G_m.dot(M)
        H = self.interface.jacobian_gram(J_m) - M.T.dot(GM)
        Je = J_m.T.dot(e_m) - GM.T.dot(self.pinv_A_m.dot(e_m))
        return H, Je

    def _map_shape_parameters(self) -> NDArray[Any]:
        # the current shape parameters: the MAP solution of the increment has the prior on those after the update
        return self.transform.as_vector()

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        # K, the first order change of the parameters per unit of the increment: the parameters after the update
        # are p + K dp. Each algorithm's, as it updates its warp (_update_warp)
        raise NotImplementedError

    def _appearance_instance(self, weights: NDArray[Any]) -> Image:
        instance = self.appearance_model.instance(weights)
        assert isinstance(instance, Image)
        return instance

    def _update_warp(self) -> None:
        raise NotImplementedError


class ProjectOut(LucasKanade):
    r"""
    Abstract class for defining Project-out AAM optimization algorithms.
    """

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        raise NotImplementedError

    def project_out(self, J: NDArray[Any]) -> NDArray[Any]:
        r"""
        Projects-out the appearance subspace from a given vector or matrix.

        :type: `ndarray`
        """
        # project-out appearance bases from a particular vector or matrix
        return J - self.A_m.dot(self.pinv_A_m.dot(J))

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> AAMAlgorithmResult:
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
        fitting_result : :map:`AAMAlgorithmResult`
            The parametric iterative fitting result.
        """

        # define cost function
        def cost_closure(
            x: NDArray[Any], f: Callable[[NDArray[Any]], NDArray[Any]]
        ) -> float:
            return x.T.dot(f(x))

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
        i_m = self.interface.masked_vector(self.i)

        # compute masked error
        self.e_m = i_m - self.a_bar_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(self.e_m, self.project_out)]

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
            i_m = self.interface.masked_vector(self.i)

            # compute masked error
            self.e_m = i_m - self.a_bar_m

            # update costs
            if costs is not None:
                costs.append(cost_closure(self.e_m, self.project_out))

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
            costs=costs,
            gt_shape=gt_shape,
        )


class ProjectOutForwardCompositional(ProjectOut):
    r"""
    Project-out Forward Compositional (POFC) Gauss-Newton algorithm.
    """

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # compute masked forward Jacobian
        J_m = self.interface.steepest_descent_images(nabla_i, self.dW_dp)
        # the masked forward Hessian and residual with the appearance model projected out
        JQJ_m, JQe_m = self._projected_out_hessian_and_Je(J_m, self.e_m)
        # solve for increments on the shape parameters
        if map_inference:
            return self.interface._map_solution(
                JQJ_m,
                JQe_m,
                self.s2_inv_L,
                self._map_shape_parameters(),
                K=self._map_parameter_jacobian(),
            )
        return -np.linalg.solve(JQJ_m, JQe_m)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Project-Out Forward Compositional Algorithm"


class ProjectOutInverseCompositional(ProjectOut):
    r"""
    Project-out Inverse Compositional (POIC) Gauss-Newton algorithm.
    """

    def _precompute(self) -> None:
        # call super method
        super(ProjectOutInverseCompositional, self)._precompute()
        # compute appearance model mean gradient
        nabla_a = self.interface.gradient(self.a_bar)
        # compute masked inverse Jacobian
        J_m = self.interface.steepest_descent_images(-nabla_a, self.dW_dp)
        # project out appearance model from it
        self.QJ_m = self.project_out(J_m)
        # compute masked inverse Hessian
        self.JQJ_m = self.QJ_m.T.dot(J_m)
        # compute masked Jacobian pseudo-inverse
        self.pinv_QJ_m = np.linalg.solve(self.JQJ_m, self.QJ_m.T)

    def _solve(self, map_inference: bool) -> NDArray[Any]:
        # solve for increments on the shape parameters
        if map_inference:
            return self.interface.solve_shape_map(
                self.JQJ_m,
                self.QJ_m,
                self.e_m,
                self.s2_inv_L,
                self._map_shape_parameters(),
                K=self._map_parameter_jacobian(),
            )
        else:
            return -self.pinv_QJ_m.dot(self.e_m)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Project-Out Inverse Compositional Algorithm"


def _appearance_jacobian_products(
    algorithm: LucasKanade, L: NDArray[Any]
) -> tuple[NDArray[Any] | None, NDArray[Any] | None]:
    r"""
    The products ``L J_0`` and ``L J_k`` of a matrix with the Jacobian of an
    inverse compositional algorithm, for ``L J(c) = L J_0 + sum_k c_k L J_k``.

    The Jacobian of the inverse compositional algorithms is the steepest
    descent images of the gradient of the appearance instance, which is the
    mean plus the components weighted by ``c``: the gradient, the zeros on the
    mask's boundary and the steepest descent images are all linear, so the
    product of ``L`` (``m x n_pixels``) with the Jacobian is ``m x m x n``
    numbers computed here once, instead of a product with ``n_pixels`` at every
    iteration. ``(None, None)`` if the interface does not warp into the
    template's mask (as the patch based ones do not), or the mean of the
    appearance model is not in it.
    """
    interface = algorithm.interface
    mean = algorithm.a_bar
    images: list[Image] = []
    for component in algorithm.A:
        image = interface._appearance_component_image(mean, component)
        if image is None:
            return None, None
        images.append(image)
    J_0 = interface.steepest_descent_images(-interface.gradient(mean), algorithm.dW_dp)
    LJ_0 = L.dot(J_0)
    nablas = np.stack([-interface.gradient(image) for image in images])
    LJ = interface._left_products_with_steepest_descent_images(
        L, nablas, algorithm.dW_dp
    )
    return LJ_0, LJ


class Simultaneous(LucasKanade):
    r"""
    Abstract class for defining Simultaneous AAM optimization algorithms.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        raise NotImplementedError

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> AAMAlgorithmResult:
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
        fitting_result : :map:`AAMAlgorithmResult`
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
        # mask warped image
        i_m = self.interface.masked_vector(self.i)

        # initialize appearance parameters by projecting masked image
        # onto masked appearance model
        self.c = self.pinv_A_m.dot(i_m - self.a_bar_m)
        self.a = self._appearance_instance(self.c)
        a_m = self.interface.masked_vector(self.a)
        c_list = [self.c]

        # compute masked error
        self.e_m = i_m - a_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(self.e_m)]

        while k < max_iters and eps > self.eps:
            # solve for increments on the appearance and shape parameters
            # simultaneously
            dc, self.dp = self._solve(map_inference)

            # update appearance parameters
            self.c = self.c + dc
            self.a = self._appearance_instance(self.c)
            a_m = self.interface.masked_vector(self.a)
            c_list.append(self.c)

            # update warp
            s_k = self.transform.target.points
            self._update_warp()
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            self.i = self.interface.warp(image)
            # mask warped image
            i_m = self.interface.masked_vector(self.i)

            # compute masked error
            self.e_m = i_m - a_m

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
            appearance_parameters=c_list,
            initial_shape=initial_shape,
            costs=costs,
            gt_shape=gt_shape,
        )

    def _A_m_T_J(self, J_m: NDArray[Any]) -> NDArray[Any]:
        # A_m^T J, for the Jacobian J_m of the appearance instance of the weights self.c
        return self.interface.left_product(self.A_m_T, J_m)

    def _solve(self, map_inference: bool) -> tuple[NDArray[Any], NDArray[Any]]:
        # compute masked Jacobian
        J_m = self._compute_jacobian()
        # the masked Hessian of the simultaneous Jacobian [-A_m, J_m], and its product with the residual, in
        # blocks: A_m^T A_m (the Gram matrix of the bases) does not change, so only A_m^T J_m is computed
        AJ = self._A_m_T_J(J_m)
        H_sim_m = np.block(
            [[self.G_m, -AJ], [-AJ.T, self.interface.jacobian_gram(J_m)]]
        )
        Je_sim_m = np.concatenate((-self.A_m.T.dot(self.e_m), J_m.T.dot(self.e_m)))
        # solve for increments on the appearance and shape parameters
        # simultaneously
        if map_inference:
            return _solve_all_map_from_Je(
                H_sim_m,
                Je_sim_m,
                self.s2_inv_S,
                self.c,
                self.s2_inv_L,
                self._map_shape_parameters(),
                self.m,
                self.n,
                self._map_parameter_jacobian(),
            )
        dq = -np.linalg.solve(H_sim_m, Je_sim_m)
        return dq[: self.m], dq[self.m :]


class SimultaneousForwardCompositional(Simultaneous):
    r"""
    Simultaneous Forward Compositional (SFC) Gauss-Newton algorithm.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # return forward Jacobian
        return self.interface.steepest_descent_images(nabla_i, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Simultaneous Forward Compositional Algorithm"


class SimultaneousInverseCompositional(Simultaneous):
    r"""
    Simultaneous Inverse Compositional (SIC) Gauss-Newton algorithm.
    """

    def _precompute(self) -> None:
        super()._precompute()
        self._AJ_0, self._AJ = _appearance_jacobian_products(self, self.A_m.T)

    def _A_m_T_J(self, J_m: NDArray[Any]) -> NDArray[Any]:
        if self._AJ is None:
            return self.interface.left_product(self.A_m_T, J_m)
        assert self._AJ_0 is not None  # computed with _AJ
        return self._AJ_0 + np.tensordot(self.c, self._AJ, axes=1)

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped appearance model gradient
        nabla_a = self.interface.gradient(self.a)
        # return inverse Jacobian
        return self.interface.steepest_descent_images(-nabla_a, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Simultaneous Inverse Compositional Algorithm"


class Alternating(LucasKanade):
    r"""
    Abstract class for defining Alternating AAM optimization algorithms.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        raise NotImplementedError

    def _precompute(self, **kwargs: Any) -> None:
        # call super method
        super(Alternating, self)._precompute()
        # compute MAP appearance Hessian
        self.AA_m_map = self.A_m.T.dot(self.A_m) + np.diag(self.s2_inv_S)

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> AAMAlgorithmResult:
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
        fitting_result : :map:`AAMAlgorithmResult`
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
        # mask warped image
        i_m = self.interface.masked_vector(self.i)

        # initialize appearance parameters by projecting masked image
        # onto masked appearance model
        c = self.pinv_A_m.dot(i_m - self.a_bar_m)
        self.a = self._appearance_instance(c)
        a_m = self.interface.masked_vector(self.a)
        c_list = [c]
        Jdp = 0

        # compute masked error
        e_m = i_m - a_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(e_m)]

        while k < max_iters and eps > self.eps:
            # solve for increment on the appearance parameters
            if map_inference:
                Ae_m_map = -self.s2_inv_S * c + self.A_m.T.dot(e_m + Jdp)
                dc = np.linalg.solve(self.AA_m_map, Ae_m_map)
            else:
                dc = self.pinv_A_m.dot(e_m + Jdp)

            # compute masked Jacobian
            J_m = self._compute_jacobian()
            # compute masked Hessian
            H_m = self.interface.jacobian_gram(J_m)
            # solve for increments on the shape parameters
            if map_inference:
                self.dp = self.interface.solve_shape_map(
                    H_m,
                    J_m,
                    e_m - self.A_m.dot(dc),
                    self.s2_inv_L,
                    self._map_shape_parameters(),
                    K=self._map_parameter_jacobian(),
                )
            else:
                self.dp = self.interface.solve_shape_ml(
                    H_m, J_m, e_m - self.A_m.dot(dc)
                )

            # update appearance parameters
            c = c + dc
            self.a = self._appearance_instance(c)
            a_m = self.interface.masked_vector(self.a)
            c_list.append(c)

            # update warp
            s_k = self.transform.target.points
            self._update_warp()
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            self.i = self.interface.warp(image)
            # mask warped image
            i_m = self.interface.masked_vector(self.i)

            # compute Jdp
            Jdp = J_m.dot(self.dp)

            # compute masked error
            e_m = i_m - a_m

            # update costs
            if costs is not None:
                costs.append(cost_closure(e_m))

            # test convergence
            eps = np.abs(np.linalg.norm(s_k - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return self.interface.algorithm_result(
            image=image,
            shapes=shapes,
            shape_parameters=p_list,
            appearance_parameters=c_list,
            initial_shape=initial_shape,
            costs=costs,
            gt_shape=gt_shape,
        )


class AlternatingForwardCompositional(Alternating):
    r"""
    Alternating Forward Compositional (AFC) Gauss-Newton algorithm.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # return forward Jacobian
        return self.interface.steepest_descent_images(nabla_i, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Alternating Forward Compositional Algorithm"


class AlternatingInverseCompositional(Alternating):
    r"""
    Alternating Inverse Compositional (AIC) Gauss-Newton algorithm.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped appearance model gradient
        nabla_a = self.interface.gradient(self.a)
        # return inverse Jacobian
        return self.interface.steepest_descent_images(-nabla_a, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Alternating Inverse Compositional Algorithm"


class ModifiedAlternating(Alternating):
    r"""
    Abstract class for defining Modified Alternating AAM optimization
    algorithms.
    """

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> AAMAlgorithmResult:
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
        fitting_result : :map:`AAMAlgorithmResult`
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
        a_m = self.a_bar_m
        c_list = []
        k = 0
        eps = np.inf

        # Compositional Gauss-Newton loop -------------------------------------

        # warp image
        self.i = self.interface.warp(image)
        # mask warped image
        i_m = self.interface.masked_vector(self.i)

        # initialize appearance parameters by projecting masked image
        # onto masked appearance model
        c = self.pinv_A_m.dot(i_m - a_m)
        self.a = self._appearance_instance(c)
        a_m = self.interface.masked_vector(self.a)
        c_list.append(c)

        # compute masked error
        e_m = i_m - a_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(e_m)]

        while k < max_iters and eps > self.eps:
            # compute masked Jacobian
            J_m = self._compute_jacobian()
            # compute masked Hessian
            H_m = self.interface.jacobian_gram(J_m)
            # solve for increments on the shape parameters
            if map_inference:
                self.dp = self.interface.solve_shape_map(
                    H_m,
                    J_m,
                    e_m,
                    self.s2_inv_L,
                    self._map_shape_parameters(),
                    K=self._map_parameter_jacobian(),
                )
            else:
                self.dp = self.interface.solve_shape_ml(H_m, J_m, e_m)

            # update warp
            s_k = self.transform.target.points
            self._update_warp()
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            self.i = self.interface.warp(image)
            # mask warped image
            i_m = self.interface.masked_vector(self.i)

            # update appearance parameters
            c = self.pinv_A_m.dot(i_m - self.a_bar_m)
            self.a = self._appearance_instance(c)
            a_m = self.interface.masked_vector(self.a)
            c_list.append(c)

            # compute masked error
            e_m = i_m - a_m

            # update costs
            if costs is not None:
                costs.append(cost_closure(e_m))

            # test convergence
            eps = np.abs(np.linalg.norm(s_k - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return self.interface.algorithm_result(
            image=image,
            shapes=shapes,
            shape_parameters=p_list,
            appearance_parameters=c_list,
            initial_shape=initial_shape,
            costs=costs,
            gt_shape=gt_shape,
        )


class ModifiedAlternatingForwardCompositional(ModifiedAlternating):
    r"""
    Modified Alternating Forward Compositional (MAFC) Gauss-Newton algorithm
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # return forward Jacobian
        return self.interface.steepest_descent_images(nabla_i, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Modified Alternating Forward Compositional Algorithm"


class ModifiedAlternatingInverseCompositional(ModifiedAlternating):
    r"""
    Modified Alternating Inverse Compositional (MAIC) Gauss-Newton algorithm
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped appearance model gradient
        nabla_a = self.interface.gradient(self.a)
        # return inverse Jacobian
        return self.interface.steepest_descent_images(-nabla_a, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Modified Alternating Inverse Compositional Algorithm"


class Wiberg(LucasKanade):
    r"""
    Abstract class for defining Wiberg AAM optimization algorithms.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        raise NotImplementedError

    def project_out(self, J: NDArray[Any]) -> NDArray[Any]:
        # project-out appearance bases from a particular vector or matrix
        return J - self.A_m.dot(self.pinv_A_m.dot(J))

    def _pinv_A_m_J(self, J_m: NDArray[Any], c: NDArray[Any]) -> NDArray[Any]:
        # A^+ J, for the Jacobian J_m of the appearance instance of the weights c
        return self.interface.left_product(self.pinv_A_m, J_m)

    def run(
        self,
        image: Image,
        initial_shape: PointCloud,
        gt_shape: PointCloud | None = None,
        max_iters: int = 20,
        return_costs: bool = False,
        map_inference: bool = False,
    ) -> AAMAlgorithmResult:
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
        fitting_result : :map:`AAMAlgorithmResult`
            The parametric iterative fitting result.
        """

        # define cost closure
        def cost_closure(
            x: NDArray[Any], f: Callable[[NDArray[Any]], NDArray[Any]]
        ) -> float:
            return x.T.dot(f(x))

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
        # mask warped image
        i_m = self.interface.masked_vector(self.i)

        # initialize appearance parameters by projecting masked image
        # onto masked appearance model
        c = self.pinv_A_m.dot(i_m - self.a_bar_m)
        self.a = self._appearance_instance(c)
        a_m = self.interface.masked_vector(self.a)
        c_list = [c]

        # compute masked error
        e_m = i_m - self.a_bar_m

        # update costs
        costs: list[float] | None = None
        if return_costs:
            costs = [cost_closure(e_m, self.project_out)]

        while k < max_iters and eps > self.eps:
            # compute masked Jacobian
            J_m = self._compute_jacobian()
            # the masked Hessian and residual with the appearance models projected out
            JQJ_m, JQe_m = self._projected_out_hessian_and_Je(
                J_m, e_m, self._pinv_A_m_J(J_m, c)
            )
            # solve for increments on the shape parameters
            if map_inference:
                self.dp = self.interface._map_solution(
                    JQJ_m,
                    JQe_m,
                    self.s2_inv_L,
                    self._map_shape_parameters(),
                    K=self._map_parameter_jacobian(),
                )
            else:
                self.dp = -np.linalg.solve(JQJ_m, JQe_m)

            # update warp
            s_k = self.transform.target.points
            self._update_warp()
            p_list.append(self.transform.as_vector())
            shapes.append(self.transform.target)

            # warp image
            self.i = self.interface.warp(image)
            # mask warped image
            i_m = self.interface.masked_vector(self.i)

            # update appearance parameters
            dc = self.pinv_A_m.dot(i_m - a_m + J_m.dot(self.dp))
            c = c + dc
            self.a = self._appearance_instance(c)
            a_m = self.interface.masked_vector(self.a)
            c_list.append(c)

            # compute masked error
            e_m = i_m - self.a_bar_m

            # update costs
            if costs is not None:
                costs.append(cost_closure(e_m, self.project_out))

            # test convergence
            eps = np.abs(np.linalg.norm(s_k - self.transform.target.points))

            # increase iteration counter
            k += 1

        # return algorithm result
        return self.interface.algorithm_result(
            image=image,
            shapes=shapes,
            shape_parameters=p_list,
            appearance_parameters=c_list,
            initial_shape=initial_shape,
            costs=costs,
            gt_shape=gt_shape,
        )


class WibergForwardCompositional(Wiberg):
    r"""
    Wiberg Forward Compositional (WFC) Gauss-Newton algorithm.
    """

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped image gradient
        nabla_i = self.interface.gradient(self.i)
        # return forward Jacobian
        return self.interface.steepest_descent_images(nabla_i, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on forward composition
        self.interface.compose_warp(self.dp, inverse=False)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=False)

    def __str__(self) -> str:
        return "Wiberg Forward Compositional Algorithm"


class WibergInverseCompositional(Wiberg):
    r"""
    Wiberg Inverse Compositional (WIC) Gauss-Newton algorithm.
    """

    def _precompute(self) -> None:
        super()._precompute()
        self._P_0, self._P = _appearance_jacobian_products(self, self.pinv_A_m)

    def _pinv_A_m_J(self, J_m: NDArray[Any], c: NDArray[Any]) -> NDArray[Any]:
        if self._P is None:
            return self.interface.left_product(self.pinv_A_m, J_m)
        assert self._P_0 is not None  # computed with _P
        return self._P_0 + np.tensordot(c, self._P, axes=1)

    def _compute_jacobian(self) -> NDArray[Any]:
        # compute warped appearance model gradient
        nabla_a = self.interface.gradient(self.a)
        # return inverse Jacobian
        return self.interface.steepest_descent_images(-nabla_a, self.dW_dp)

    def _update_warp(self) -> None:
        # update warp based on inverse composition
        self.interface.compose_warp(self.dp, inverse=True)

    def _map_parameter_jacobian(self) -> NDArray[Any]:
        return self.interface.parameter_jacobian(inverse=True)

    def __str__(self) -> str:
        return "Wiberg Inverse Compositional Algorithm"
