from __future__ import annotations

from typing import Any, TYPE_CHECKING

import abc
import numpy as np
from numpy.fft import fftn, ifftn, fft2
import scipy.linalg

from menpo.feature import normalize_norm

from .linearisation import Linearisation, template_frame_gradient

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from menpo.image.base import Image


# TODO: Do we want residuals to support masked templates?
class Residual(object):
    """
    An abstract base class for calculating the residual between two images
    within the Lucas-Kanade algorithm. The classes were designed
    specifically to work within the Lucas-Kanade framework and so no
    guarantee is made that calling methods on these subclasses will generate
    correct results.
    """

    @classmethod
    def gradient(cls, image: Image) -> Any:
        r"""
        Calculates the gradient of an image in the template frame (the
        template, or an image warped onto it), set to zero on the boundary of
        its mask.

        Parameters
        ----------
        image : `menpo.image.MaskedImage`
            The image to calculate the gradients for.
        """
        return template_frame_gradient(image)

    @abc.abstractmethod
    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        pass

    @abc.abstractmethod
    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        J : ``(N, n_params)`` `ndarray`
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        pass

    @abc.abstractmethod
    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        These are defined, for the forward additive algorithm, as:

        .. math::
            \sum_x [ \nabla I \frac{\partial W}{\partial p} ]^T [ T(x) - I(W(x;p)) ]

        Parameters
        ----------
        J : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        pass

    @abc.abstractmethod
    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        # compares the warped image with the template, keeping what the update and the cost need
        pass

    @abc.abstractmethod
    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost, of the last images compared
        (by :meth:`steepest_descent_update` or :meth:`cost`).

        Returns
        -------
        cost : `float`
            The cost value.
        """
        pass

    def cost(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> float:
        r"""
        The cost of a warped image against the template, without a step: the
        cost of the warp a fit ends at, which no iteration compared.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises.
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        cost : `float`
            The cost value.
        """
        self._compare(linearisation, image, template)
        return self.cost_closure()


class SSD(Residual):
    r"""
    Class for Sum of Squared Differences residual.

    References
    ----------
    .. [1] B.D. Lucas, and T. Kanade, "An iterative image registration
        technique with an application to stereo vision", International Joint
        Conference on Artificial Intelligence, pp. 674-679, 1981.
    """

    def __init__(self, kernel: NDArray[Any] | None = None) -> None:
        self._kernel = kernel

    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        # compute gradient
        # grad:  dims x ch x h x w
        grad = linearisation.gradient()
        n_dims = grad.n_dims
        nabla = grad.as_vector().reshape(
            (n_dims, grad.n_channels // n_dims) + grad.shape
        )

        # compute steepest descent images
        # gradient: dims x ch x h x w
        # dw_dp:    dims x    x h x w x params
        # sdi:             ch x h x w x params
        sdi = np.einsum("dc...,d...p->c...p", nabla, np.ascontiguousarray(dW_dp))

        if self._kernel is None:
            # reshape steepest descent images
            # sdi:           (ch x h x w) x params
            # filtered_sdi:  (ch x h x w) x params
            sdi = sdi.reshape((-1, sdi.shape[-1]))
            filtered_sdi = sdi
        else:
            # if required, filter steepest descent images
            # fft_sdi:  ch x h x w x params
            filtered_sdi = ifftn(
                self._kernel[..., None] * fftn(sdi, axes=(-3, -2)), axes=(-3, -2)
            )
            # reshape steepest descent images
            # sdi:           (ch x h x w) x params
            # filtered_sdi:  (ch x h x w) x params
            sdi = sdi.reshape((-1, sdi.shape[-1]))
            filtered_sdi = filtered_sdi.reshape(sdi.shape)

        return filtered_sdi, sdi

    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        sdi2 : ``(N, n_params)`` `ndarray` or ``None``, optional
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        # compute hessian
        # sdi.T:   params x (ch x h x w)
        # sdi:              (ch x h x w) x params
        # hessian: params x               x params
        if sdi2 is None:
            H = sdi.T.dot(sdi)
        else:
            H = sdi.T.dot(sdi2)
        return H

    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        These are defined, for the forward additive algorithm, as:

        .. math::
            \sum_x [ \nabla I \frac{\partial W}{\partial p} ]^T [ T(x) - I(W(x;p)) ]

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        self._compare(linearisation, image, template)
        return sdi.T.dot(self._error_img)

    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        linearised, reference = linearisation.order(image, template)
        self._error_img = linearised.as_vector() - reference.as_vector()

    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost.

        Returns
        -------
        cost : `float`
            The cost value.
        """

        def cost_closure(x: NDArray[Any], k: NDArray[Any] | None) -> Any:
            if k is None:
                return x.T.dot(x)
            else:
                # x: ch x h x w, filtered on every channel by the (h x w)
                # Fourier-domain kernel
                x = x.reshape((-1,) + k.shape[-2:])
                kx = ifftn(k * fftn(x, axes=(-2, -1)), axes=(-2, -1))
                return np.real(x.ravel().dot(kx.ravel()))

        return cost_closure(self._error_img, self._kernel)

    def __str__(self) -> str:
        return "Sum of Squared Differences Residual"


# TODO: Does not support masked templates at the moment
class FourierSSD(Residual):
    r"""
    Class for Sum of Squared Differences on the Fourier domain residual.

    References
    ----------
    .. [1] A.B. Ashraf, S. Lucey, and T. Chen. "Fast Image Alignment in the
        Fourier Domain", IEEE Proceedings of International Conference on
        Computer Vision and Pattern Recognition, pp. 2480-2487, 2010.
    """

    def __init__(self, kernel: NDArray[Any] | None = None) -> None:
        self._kernel = kernel

    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        # compute gradient
        # grad:  dims x ch x h x w
        grad = linearisation.gradient()
        n_dims = grad.n_dims
        nabla = grad.as_vector().reshape(
            (n_dims, grad.n_channels // n_dims) + grad.shape
        )

        # compute steepest descent images
        # gradient: dims x ch x h x w
        # dw_dp:    dims x    x h x w x params
        # sdi:             ch x h x w x params
        sdi = np.einsum("dc...,d...p->c...p", nabla, np.ascontiguousarray(dW_dp))

        # compute steepest descent images fft
        # fft_sdi:  ch x h x w x params
        fft_sdi = fftn(sdi, axes=(-3, -2))

        if self._kernel is None:
            # reshape steepest descent images
            # fft_sdi:           (ch x h x w) x params
            # filtered_fft_sdi:  (ch x h x w) x params
            fft_sdi = fft_sdi.reshape((-1, fft_sdi.shape[-1]))
            filtered_fft_sdi = fft_sdi
        else:
            # if required, filter steepest descent images
            filtered_fft_sdi = self._kernel[..., None] * fft_sdi
            # reshape steepest descent images
            # fft_sdi:           (ch x h x w) x params
            # filtered_fft_sdi:  (ch x h x w) x params
            fft_sdi = fft_sdi.reshape((-1, fft_sdi.shape[-1]))
            filtered_fft_sdi = filtered_fft_sdi.reshape(fft_sdi.shape)

        return filtered_fft_sdi, fft_sdi

    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        sdi2 : ``(N, n_params)`` `ndarray` or ``None``, optional
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        if sdi2 is None:
            H = sdi.conjugate().T.dot(sdi)
        else:
            H = sdi.conjugate().T.dot(sdi2)
        return H

    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        These are defined, for the forward additive algorithm, as:

        .. math::
            \sum_x [ \nabla I \frac{\partial W}{\partial p} ]^T [ T(x) - I(W(x;p)) ]

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        # compute error image
        # error_img:  ch x h x w
        self._compare(linearisation, image, template)

        # compute error image fft
        # fft_error_img:  ch x (h x w)
        fft_error_img = fft2(self._error_img)

        # compute steepest descent update
        # fft_sdi:        params x (ch x h x w)
        # fft_error_img:           (ch x h x w)
        # fft_sdu:        params
        return sdi.conjugate().T.dot(fft_error_img.ravel())

    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        linearised, reference = linearisation.order(image, template)
        self._error_img = linearised.pixels - reference.pixels

    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost.

        Returns
        -------
        cost : `float`
            The cost value.
        """

        def cost_closure(x: NDArray[Any], k: NDArray[Any] | None) -> Any:
            if k is None:
                return x.ravel().T.dot(x.ravel())
            else:
                # x: ch x h x w, filtered on every channel by the (h x w)
                # Fourier-domain kernel
                kx = ifftn(k * fftn(x, axes=(-2, -1)), axes=(-2, -1))
                return np.real(x.ravel().dot(kx.ravel()))

        return cost_closure(self._error_img, self._kernel)

    def __str__(self) -> str:
        return "Fourier Sum of Squared Differences Residual"


class ECC(Residual):
    r"""
    Class for Enhanced Correlation Coefficient residual.

    References
    ----------
    .. [1] G.D. Evangelidis, and E.Z. Psarakis. "Parametric Image Alignment
        Using Enhanced Correlation Coefficient Maximization", IEEE Transactions
        on Pattern Analysis and Machine Intelligence, 30(10): 1858-1865, 2008.
    """

    def _normalise_images(self, image: Image) -> Image:
        # TODO: do we need to copy the image?
        # TODO: is this supposed to be per channel normalization?
        return normalize_norm(image)

    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        # compute the gradient of the normalised image
        # gradient:  dims x ch x pixels
        # the error compares the zero-mean, unit-norm images, so the gradient of
        # the linearised image is divided by the norm of its zero-mean region in
        # the template frame (the mean is a constant and has no gradient)
        w = linearisation.warped().as_vector()
        grad = linearisation.gradient()
        n_dims = grad.n_dims
        grad_pixels = grad.as_vector() / np.linalg.norm(w - w.mean())
        grad_pixels = grad_pixels.reshape(
            (n_dims, grad.n_channels // n_dims) + grad.shape
        )

        # compute steepest descent images
        # gradient: dims x ch x pixels
        # dw_dp:    dims x    x pixels x params
        # sdi:             ch x pixels x params
        sdi = np.einsum("dc...,d...p->c...p", grad_pixels, np.ascontiguousarray(dW_dp))

        # reshape steepest descent images
        # sdi: (ch x pixels) x params
        sdi = sdi.reshape((-1, sdi.shape[-1]))

        return sdi, sdi

    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        sdi2 : ``(N, n_params)`` `ndarray` or ``None``, optional
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        # compute hessian
        # sdi.T:   params x (ch x h x w)
        # sdi:              (ch x h x w) x params
        # hessian: params x               x params
        if sdi2 is None:
            H = sdi.T.dot(sdi)
        else:
            H = sdi.T.dot(sdi2)
        # Cholesky factor of the Gauss-Newton Hessian, used to apply H^-1
        self._H_factor = scipy.linalg.cho_factor(H)
        return H

    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        With the zero-mean, unit-norm warped image :math:`w` and template
        :math:`t`, the steepest descent images :math:`G` and
        :math:`P = G H^{-1} G^T`, the update maximises the linearised correlation
        coefficient (Evangelidis and Psarakis, eq. 21-23): with :math:`l` the
        linearised vector and :math:`r` the one it is correlated with,
        :math:`\Delta p = H^{-1} G^T (\lambda r - l)` and
        :math:`\lambda = \frac{\|l\|^2 - l^T P l}{r^T l - r^T P l}` (eq. 23
        when the denominator is not positive). The forward algorithms
        linearise the image (:math:`l = w`, :math:`r = t`), the inverse one
        the template (:math:`l = t`, :math:`r = w`): the returned update is
        :math:`G^T (l - \lambda r)`, applied as
        :math:`\Delta p = -H^{-1} G^T (l - \lambda r)`.

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        # e = lin - lambda ref for the linearised image lin and the other, ref:
        # dp = -H^-1 G^T e maximises their linearised correlation
        self._compare(linearisation, image, template)
        lin, ref = self._normalised
        self._error_img = self._linearised_error(sdi, lin, ref)
        return sdi.T.dot(self._error_img)

    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        linearised, reference = linearisation.order(image, template)
        lin = linearisation.features(linearised, self._normalised_vector)
        ref = linearisation.features(reference, self._normalised_vector)
        self._normalised: tuple[NDArray[Any], NDArray[Any]] = (lin, ref)

    def _normalised_vector(self, image: Image) -> NDArray[Any]:
        # the zero-mean, unit-norm image as a vector
        return self._normalise_images(image).as_vector()

    def _linearised_error(
        self, sdi: NDArray[Any], lin: NDArray[Any], ref: NDArray[Any]
    ) -> NDArray[Any]:
        # lin - lambda ref, for the linearised vector lin (lin + G dp) and the one it is correlated with, ref
        G_lin = sdi.T.dot(lin)
        G_ref = sdi.T.dot(ref)
        H_inv_G_lin = scipy.linalg.cho_solve(self._H_factor, G_lin)
        H_inv_G_ref = scipy.linalg.cho_solve(self._H_factor, G_ref)

        # lambda = (|lin|^2 - lin P lin) / (ref lin - ref P lin)
        lin_P_lin = np.dot(G_lin, H_inv_G_lin)
        num = np.dot(lin, lin) - lin_P_lin
        den = np.dot(ref, lin) - np.dot(G_ref, H_inv_G_lin)

        # Calculate lambda to choose the step size
        # Avoid division by zero
        if den > 0:
            l = num / den
        else:
            ref_P_ref = np.dot(G_ref, H_inv_G_ref)
            l1 = np.sqrt(lin_P_lin / ref_P_ref)
            l2 = -den / ref_P_ref
            l = np.maximum(l1, l2)
        return lin - l * ref

    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost: one less the correlation
        coefficient :math:`\rho` of the two images, which the fit maximises.
        It is half the sum of squared differences of the zero-mean, unit-norm
        images, :math:`1 - \rho = \frac{1}{2}\|\bar{w} - \bar{t}\|^2`, so it
        is 0 for images equal up to gain and offset and falls as the fit
        converges, as the other residuals' costs do.

        Returns
        -------
        cost : `float`
            The cost value, in :math:`[0, 2]`.
        """

        def cost_closure(x: NDArray[Any], y: NDArray[Any]) -> Any:
            return 1 - x.T.dot(y)

        return cost_closure(*self._normalised)

    def __str__(self) -> str:
        return "Enhanced Correlation Coefficient Residual"


class GradientImages(Residual):
    r"""
    Class for Gradient Images residual.

    References
    ----------
    .. [1] G. Tzimiropoulos, S. Zafeiriou, and M. Pantic. "Robust and
        Efficient Parametric Face Alignment", IEEE Proceedings of International
        Conference on Computer Vision (ICCV), pp. 1847-1854, November 2011.
    """

    def _features(self, image: Image) -> Image:
        # the regularised gradient of an image in the template frame
        return self._regularise_gradients(self.gradient(image))

    def _regularise_gradients(self, grad: Image) -> Image:
        pixels = grad.pixels
        ab = np.sqrt(np.sum(pixels**2, axis=0))
        m_ab = np.median(ab)
        ab = ab + m_ab
        grad.pixels = pixels / ab
        return grad

    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        # the linearised image and the Jacobian in the template frame
        image, dW_dp = linearisation.in_template_frame(dW_dp)
        n_dims = image.n_dims
        n_channels = image.n_channels

        # the features are psi = g / (|g| + m), with g the gradient and m the
        # median of |g|; their derivative is taken directly. psi is not a
        # gradient field, so d_y psi_x != d_x psi_y
        # d_psi:  dims x dims x ch x h x w  (derivative axis first)
        psi = self._regularise_gradients(self.gradient(image))
        d_psi = self.gradient(psi).pixels
        d_psi = d_psi.reshape(
            (image.n_dims, image.n_dims, image.n_channels) + image.shape
        )

        # compute steepest descent images
        # d_psi:  dims x dims x ch x h x w
        # dw_dp:  dims x             h x w x params
        # sdi:           dims x ch x h x w x params
        sdi = np.einsum("dkc...,d...p->kc...p", d_psi, np.ascontiguousarray(dW_dp))

        # reshape steepest descent images
        # sdi: (dims x ch x pixels) x params
        sdi = sdi.reshape((-1, sdi.shape[-1]))

        return sdi, sdi

    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        sdi2 : ``(N, n_params)`` `ndarray` or ``None``, optional
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        # compute hessian
        # sdi.T:   params x (ch x h x w)
        # sdi:              (ch x h x w) x params
        # hessian: params x               x params
        if sdi2 is None:
            H = sdi.T.dot(sdi)
        else:
            H = sdi.T.dot(sdi2)
        return H

    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        These are defined, for the forward additive algorithm, as:

        .. math::
            \sum_x [ \nabla I \frac{\partial W}{\partial p} ]^T [ T(x) - I(W(x;p)) ]

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        # compute vectorized error_image
        # error_img: (dims x ch x pixels)
        self._compare(linearisation, image, template)

        # compute steepest descent update
        # sdi.T:      params x (dims x ch x pixels)
        # error_img:           (dims x ch x pixels)
        # sdu:        params
        return sdi.T.dot(self._error_img)

    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        # the regularised gradients of the image and the template
        linearised, reference = linearisation.order(image, template)
        IWxp_grad = linearisation.features(linearised, self._features)
        template_grad = linearisation.features(reference, self._features)
        self._error_img = IWxp_grad.as_vector() - template_grad.as_vector()

    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost.

        Returns
        -------
        cost : `float`
            The cost value.
        """

        def cost_closure(x: NDArray[Any]) -> Any:
            return x.T.dot(x)

        return cost_closure(self._error_img)

    def __str__(self) -> str:
        return "Gradient Image Residual"


class GradientCorrelation(Residual):
    r"""
    Class for Gradient Correlation residual.

    References
    ----------
    .. [1] G. Tzimiropoulos, S. Zafeiriou, and M. Pantic. "Robust and
        Efficient Parametric Face Alignment", IEEE Proceedings of International
        Conference on Computer Vision (ICCV), pp. 1847-1854, November 2011.
    """

    def _orientations(self, image: Image) -> tuple[NDArray[Any], NDArray[Any]]:
        # cos and sin of the gradient orientation (axis 0 is y, axis 1 is x)
        # grad:              dims x ch x pixels
        # cos_phi, sin_phi:         ch x pixels
        grad = self.gradient(image)
        grad = grad.as_vector().reshape((image.n_dims, image.n_channels) + image.shape)
        phi = np.angle(grad[1, ...] + 1j * grad[0, ...])
        return np.cos(phi), np.sin(phi)

    def steepest_descent_images(
        self, linearisation: Linearisation, dW_dp: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""
        Calculates the standard steepest descent images.

        Within the forward additive framework this is defined as

        .. math::
             \nabla I \frac{\partial W}{\partial p}

        The input image is vectorised (`N`-pixels) so that masked images can
        be handled.

        Parameters
        ----------
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        VT_dW_dp : ``(N, n_params)`` `ndarray`
            The steepest descent images
        """
        # the linearised image and the Jacobian in the template frame
        image, dW_dp = linearisation.in_template_frame(dW_dp)
        n_dims = image.n_dims
        n_channels = image.n_channels

        # the orientation phi of the gradient has the derivative
        # d phi = cos(phi) d sin(phi) - sin(phi) d cos(phi)
        # cos_phi, sin_phi:  ch x h x w
        # d_sin, d_cos:      dims x ch x h x w  (derivative axis first)
        # d_phi:             dims x ch x h x w
        cos_phi, sin_phi = self._orientations(image)
        unit = image.copy()
        unit.pixels = np.concatenate((sin_phi, cos_phi), axis=0)
        d_unit = self.gradient(unit).pixels
        d_unit = d_unit.reshape((image.n_dims, 2) + sin_phi.shape)
        d_phi = cos_phi * d_unit[:, 0] - sin_phi * d_unit[:, 1]

        # compute steepest descent images
        # d_phi:  dims x ch x h x w
        # dw_dp:  dims x      h x w x params
        # sdi:           ch x h x w x params
        sdi = np.einsum("dc...,d...p->c...p", d_phi, np.ascontiguousarray(dW_dp))

        # reshape steepest descent images
        # sdi: (ch x pixels) x params
        sdi = sdi.reshape((-1, sdi.shape[-1]))

        return sdi, sdi

    def hessian(
        self, sdi: NDArray[Any], sdi2: NDArray[Any] | None = None
    ) -> NDArray[Any]:
        r"""
        Calculates the Gauss-Newton approximation to the Hessian.

        This is abstracted because some residuals expect the Hessian to be
        pre-processed. The Gauss-Newton approximation to the Hessian is
        defined as:

        .. math::
            \mathbf{J J^T}

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        sdi2 : ``(N, n_params)`` `ndarray` or ``None``, optional
            The steepest descent images.

        Returns
        -------
        H : ``(n_params, n_params)`` `ndarray`
            The approximation to the Hessian
        """
        # compute hessian
        # sdi.T:   params x (ch x h x w)
        # sdi:              (ch x h x w) x params
        # hessian: params x               x params
        if sdi2 is None:
            H = sdi.T.dot(sdi)
        else:
            H = sdi.T.dot(sdi2)
        return H

    def steepest_descent_update(
        self,
        sdi: NDArray[Any],
        linearisation: Linearisation,
        image: Image,
        template: Image,
    ) -> NDArray[Any]:
        r"""
        Calculates the steepest descent parameter updates.

        These are defined, for the forward additive algorithm, as:

        .. math::
            \sum_x [ \nabla I \frac{\partial W}{\partial p} ]^T [ T(x) - I(W(x;p)) ]

        Parameters
        ----------
        sdi : ``(N, n_params)`` `ndarray`
            The steepest descent images.
        linearisation : :map:`Linearisation`
            What the algorithm linearises: the template, or the warped image.
            The error is the linearised image's less the other's
            (:meth:`Linearisation.order`).
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        sd_delta_p : ``(n_params,)`` `ndarray`
            The steepest descent parameter updates.
        """
        # compute error image sin(phi_image - phi_template), and the step size
        # N / sum(cos(phi_image - phi_template))
        self._compare(linearisation, image, template)

        # compute steepest descent update
        # sdi:       (ch x pixels) x params
        # error_img: (ch x pixels)
        # sdu:                      params
        sdu = sdi.T.dot(self._error_img)
        return self._l * sdu

    def _compare(
        self, linearisation: Linearisation, image: Image, template: Image
    ) -> None:
        # the IGOs of the image and the template
        # cos_phi, sin_phi:  ch x pixels
        linearised, reference = linearisation.order(image, template)
        IWxp_cos_phi, IWxp_sin_phi = linearisation.features(
            linearised, self._orientations
        )
        cos_phi, sin_phi = linearisation.features(reference, self._orientations)
        # error_img:  (ch x h x w)
        self._error_img = (cos_phi * IWxp_sin_phi - sin_phi * IWxp_cos_phi).ravel()
        qp = np.sum(cos_phi * IWxp_cos_phi + sin_phi * IWxp_sin_phi)
        self._l = self._error_img.size / qp

    def cost_closure(self) -> float:
        r"""
        Method to compute the optimization cost: one less the mean cosine of
        the difference :math:`\Delta\phi` of the two images' gradient
        orientations, which the fit maximises. It is the mean of
        :math:`1 - \cos\Delta\phi = 2 \sin^2(\Delta\phi / 2)`, so it is 0 for
        equal orientations and falls as the fit converges, as the other
        residuals' costs do.

        Returns
        -------
        cost : `float`
            The cost value, in :math:`[0, 2]`.
        """

        def cost_closure(x: NDArray[Any]) -> Any:
            # x = N / sum(cos(dphi)), the step size
            return 1 - 1 / x

        return cost_closure(self._l)

    def __str__(self) -> str:
        return "Gradient Correlation Residual"
