from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from menpo.image.base import Image
    from numpy.typing import NDArray

    from menpofit.aam.algorithm.lk import LucasKanadeBaseInterface


class Linearisation(object):
    r"""
    What a compositional AAM or ATM Lucas-Kanade algorithm linearises, and how
    it updates its warp with the increment it solves for.

    The error of every algorithm is the warped image less the template (the
    appearance instance of an AAM, the template of an ATM). The forward
    compositional algorithms linearise the warped image, and the inverse
    compositional ones the template: the algorithm families (project-out,
    simultaneous, alternating, Wiberg) ask this object, never which of the two
    they are, as the residuals of the Lucas-Kanade image alignment algorithms
    (``menpofit.lk``) ask theirs.
    """

    def linearised(self, image: Image, template: Image) -> Image:
        r"""
        The image the algorithm linearises.

        Parameters
        ----------
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.

        Returns
        -------
        linearised : `menpo.image.MaskedImage`
            ``image`` or ``template``.
        """
        raise NotImplementedError

    def gradient(
        self, interface: LucasKanadeBaseInterface, linearised: Image
    ) -> NDArray[Any]:
        r"""
        The gradient of the error with respect to a shift of the linearised
        image: the linearised image's gradient, negated for the template,
        which is subtracted.

        Parameters
        ----------
        interface : ``LucasKanadeBaseInterface``
            The interface that computes gradients.
        linearised : `menpo.image.MaskedImage`
            The linearised image.

        Returns
        -------
        gradient : `ndarray`
            As the interface's ``gradient`` returns it.
        """
        raise NotImplementedError

    def steepest_descent_images(
        self,
        interface: LucasKanadeBaseInterface,
        image: Image,
        template: Image,
        dW_dp: NDArray[Any],
    ) -> NDArray[Any]:
        r"""
        The Jacobian of the error with respect to the increment.

        Parameters
        ----------
        interface : ``LucasKanadeBaseInterface``
            The interface.
        image : `menpo.image.MaskedImage`
            The warped image.
        template : `menpo.image.MaskedImage`
            The template.
        dW_dp : `ndarray`
            The Jacobian of the warp.

        Returns
        -------
        J : ``(n_sampled_pixels * n_channels, n_params)`` `ndarray`
        """
        return interface.steepest_descent_images(
            self.gradient(interface, self.linearised(image, template)), dW_dp
        )

    def compose_warp(
        self, interface: LucasKanadeBaseInterface, dp: NDArray[Any]
    ) -> None:
        r"""
        Updates the warp with the increment.

        Parameters
        ----------
        interface : ``LucasKanadeBaseInterface``
            The interface that holds the warp.
        dp : ``(n_params,)`` `ndarray`
            The increment.
        """
        raise NotImplementedError

    def parameter_jacobian(self, interface: LucasKanadeBaseInterface) -> NDArray[Any]:
        r"""
        The first order change of the parameters per unit of the increment, as
        :meth:`compose_warp` updates them: the parameters after the update are
        ``p + K dp``.

        Parameters
        ----------
        interface : ``LucasKanadeBaseInterface``
            The interface that holds the warp.

        Returns
        -------
        K : ``(n_params, n_params)`` `ndarray`
        """
        raise NotImplementedError


class LinearisedWarpedImage(Linearisation):
    r"""
    The forward compositional algorithms linearise the warped image, and
    compose the warp with the increment.
    """

    def linearised(self, image: Image, template: Image) -> Image:
        return image

    def gradient(
        self, interface: LucasKanadeBaseInterface, linearised: Image
    ) -> NDArray[Any]:
        return interface.gradient(linearised)

    def compose_warp(
        self, interface: LucasKanadeBaseInterface, dp: NDArray[Any]
    ) -> None:
        interface.compose_warp(dp)

    def parameter_jacobian(self, interface: LucasKanadeBaseInterface) -> NDArray[Any]:
        return interface.parameter_jacobian()


class LinearisedTemplate(Linearisation):
    r"""
    The inverse compositional algorithms linearise the template, and compose
    the warp with the inverse of the increment's, which to first order is the
    warp of the negated increment.
    """

    def linearised(self, image: Image, template: Image) -> Image:
        return template

    def gradient(
        self, interface: LucasKanadeBaseInterface, linearised: Image
    ) -> NDArray[Any]:
        return -interface.gradient(linearised)

    def compose_warp(
        self, interface: LucasKanadeBaseInterface, dp: NDArray[Any]
    ) -> None:
        interface.compose_warp(-dp)

    def parameter_jacobian(self, interface: LucasKanadeBaseInterface) -> NDArray[Any]:
        return -interface.parameter_jacobian()
