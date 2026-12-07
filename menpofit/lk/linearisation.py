from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.feature import gradient
from menpo.image.masked import MaskedImage

if TYPE_CHECKING:
    from menpo.image.base import Image
    from numpy.typing import NDArray


def template_frame_gradient(image: Image) -> MaskedImage:
    r"""
    The gradient of an image in the template frame (the template, or an image
    warped onto it), set to zero on the boundary of its mask, where it cannot
    be computed reliably.

    Parameters
    ----------
    image : `menpo.image.MaskedImage`
        The image, in the template frame.

    Returns
    -------
    gradient : `menpo.image.MaskedImage`
        The ``(n_dims * n_channels)`` channel gradient: every channel's
        gradient along the first axis, then along the second.
    """
    grad = gradient(image)
    # images in the template frame are masked (the template's mask)
    assert isinstance(grad, MaskedImage)
    return grad.set_boundary_pixels()


class Linearisation(object):
    r"""
    What a Lucas-Kanade algorithm linearises, for a residual to compute its
    steepest descent images and its update.

    The three algorithms linearise either the template (inverse
    compositional) or the warped image (forward compositional, and forward
    additive, which linearises it in the frame of the input image). A residual
    asks this object, never which algorithm it is used by:

    - :meth:`gradient` and :meth:`in_template_frame` give the linearised image
      and its derivatives in the template frame, for the steepest descent
      images;
    - :meth:`order` puts the warped image and the template in the order
      ``(linearised, reference)``. The residual's error is always the
      linearised image's features less the reference's, and every algorithm
      takes the step :math:`\Delta p = -H^{-1} J^T e`.
    """

    def warped(self) -> Image:
        r"""
        The linearised image in the template frame.

        :type: `menpo.image.MaskedImage`
        """
        raise NotImplementedError

    def gradient(self) -> MaskedImage:
        r"""
        The gradient of the linearised image in the template frame.

        Returns
        -------
        gradient : `menpo.image.MaskedImage`
            The ``(n_dims * n_channels)`` channel gradient.
        """
        return template_frame_gradient(self.warped())

    def in_template_frame(self, dW_dp: NDArray[Any]) -> tuple[Image, NDArray[Any]]:
        r"""
        The linearised image in the template frame, and the Jacobian that
        moves it there with the warp's parameters.

        Parameters
        ----------
        dW_dp : ``(n_dims, h, w, n_params)`` `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        image : `menpo.image.MaskedImage`
            The linearised image in the template frame.
        dx_dp : ``(n_dims, h, w, n_params)`` `ndarray`
            How the parameters move it, in the template frame.
        """
        return self.warped(), dW_dp

    def order(self, image: Image, template: Image) -> tuple[Image, Image]:
        r"""
        The warped image and the template as ``(linearised, reference)``.

        Parameters
        ----------
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        linearised, reference : `menpo.image.MaskedImage`
            The image the algorithm linearises, and the other one.
        """
        return image, template


class LinearisedTemplate(Linearisation):
    r"""
    The inverse compositional algorithm linearises the template.

    Parameters
    ----------
    template : `menpo.image.MaskedImage`
        The template.
    """

    def __init__(self, template: Image) -> None:
        self.template = template

    def warped(self) -> Image:
        return self.template

    def order(self, image: Image, template: Image) -> tuple[Image, Image]:
        return template, image


class LinearisedWarpedImage(Linearisation):
    r"""
    The forward compositional algorithm linearises the warped image, in the
    template frame.

    Parameters
    ----------
    warped_image : `menpo.image.MaskedImage`
        The input image warped onto the template.
    """

    def __init__(self, warped_image: Image) -> None:
        self.warped_image = warped_image

    def warped(self) -> Image:
        return self.warped_image


class LinearisedImage(Linearisation):
    r"""
    The forward additive algorithm linearises the warped image in the frame of
    the input image: its gradient is that of the input image, warped onto the
    template, and a change of the parameters moves the warped image by
    :math:`(\partial W / \partial x)^{-1} (\partial W / \partial p)` in the
    template frame.

    Parameters
    ----------
    image : `menpo.image.Image`
        The input image.
    template : `menpo.image.MaskedImage`
        The template.
    transform : `subclass` of :map:`DP` and :map:`DX`
        The current warp, from the template frame to the input image.
    """

    def __init__(self, image: Image, template: MaskedImage, transform: Any) -> None:
        self.image = image
        self.template = template
        self.transform = transform

    def warped(self) -> Image:
        return self.image.warp_to_mask(
            self.template.mask, self.transform, warp_landmarks=False
        )

    def gradient(self) -> MaskedImage:
        # the input image's gradient, warped onto the template
        grad = gradient(self.image)
        return grad.warp_to_mask(
            self.template.mask, self.transform, warp_landmarks=False
        )

    def in_template_frame(self, dW_dp: NDArray[Any]) -> tuple[Image, NDArray[Any]]:
        # dW_dx[i, j, k]: derivative of the j'th coordinate of the warp of the
        # i'th pixel with respect to its k'th coordinate (axis 0 may have
        # length 1 for affine warps)
        dW_dx = self.transform.d_dx(self.template.indices())
        dx_dW = np.linalg.inv(dW_dx)
        dx_dW = np.broadcast_to(
            dx_dW.reshape((-1,) + dW_dp.shape[1:-1] + dx_dW.shape[-2:])
            if dx_dW.shape[0] > 1
            else dx_dW,
            dW_dp.shape[1:-1] + dx_dW.shape[-2:],
        )
        return self.warped(), np.einsum("...jk,k...p->j...p", dx_dW, dW_dp)
