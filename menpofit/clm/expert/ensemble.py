from __future__ import annotations

from typing import Any, TYPE_CHECKING

from functools import partial
import numpy as np
from scipy.stats import multivariate_normal

from menpo.feature import normalize_norm
from menpo.shape import PointCloud
from menpo.image import Image
from menpo.base import name_of_callable

from menpofit.base import build_grid
from menpofit.math.fft_utils import fft2, ifft2, fftshift, pad, crop, fft_convolve2d_sum
from menpofit.visualize import print_progress

from .base import IncrementalCorrelationFilterThinWrapper, probability_map

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from numpy.typing import NDArray


channel_normalize_norm = partial(
    normalize_norm, mode="per_channel", error_on_divide_by_zero=False
)


class ExpertEnsemble(object):
    r"""
    Abstract class for defining an ensemble of patch experts that correspond
    to landmark points.
    """

    @property
    def n_experts(self) -> int:
        r"""
        Returns the number of experts.

        :type: `int`
        """
        raise NotImplementedError()

    @property
    def search_shape(self) -> tuple[int, int]:
        r"""
        Returns the search shape (`patch_shape`).

        :type: (`int`, `int`)
        """
        raise NotImplementedError()

    def predict_response(self, image: Image, shape: PointCloud) -> NDArray[Any]:
        r"""
        Method for predicting the response of the experts on a given image.

        Parameters
        ----------
        image : `menpo.image.Image` or `subclass`
            The test image.
        shape : `menpo.shape.PointCloud`
            The shape that corresponds to the image from which the patches
            will be extracted.

        Returns
        -------
        response : ``(n_experts, 1, height, width)`` `ndarray`
            The response of each expert.
        """
        raise NotImplementedError()

    def predict_probability(self, image: Image, shape: PointCloud) -> NDArray[Any]:
        r"""
        Method for predicting the probability map of the response experts on a
        given image. Note that the provided shape must have the same number of
        points as the number of experts.

        Parameters
        ----------
        image : `menpo.image.Image` or `subclass`
            The test image.
        shape : `menpo.shape.PointCloud`
            The shape that corresponds to the image from which the patches
            will be extracted.

        Returns
        -------
        probability_map : ``(n_experts, 1, height, width)`` `ndarray`
            The probability map of the response of each expert.
        """
        # Predict responses
        responses = self.predict_response(image, shape)
        # Turn them into proper probability maps
        return probability_map(responses)


# TODO: Should convolutional experts of ensembles support patch features?
class ConvolutionBasedExpertEnsemble(ExpertEnsemble):
    r"""
    Base class for defining an ensemble of convolution-based patch experts.
    """

    # what a subclass sets up in its constructor and in ``_train``
    patch_shape: tuple[int, int]
    context_shape: tuple[int, int]
    patch_normalisation: Callable[..., Any]
    sample_offsets: NDArray[Any] | None
    cosine_mask: bool
    response: NDArray[Any]
    fft_padded_filters: NDArray[Any]
    #: each expert's cross spectral energy of its patches with the desired response (``sXY`` of :map:`mccf`)
    cross_spectral_energies: NDArray[Any]
    #: each expert's auto spectral energy of its patches (``sXX`` of :map:`mccf`)
    auto_spectral_energies: NDArray[Any]
    n_images: int

    def _train(
        self,
        images: Sequence[Image],
        shapes: Sequence[PointCloud],
        prefix: str = "",
        verbose: bool = False,
        increment: bool = False,
    ) -> None:
        raise NotImplementedError

    @property
    def n_experts(self) -> int:
        r"""
        Returns the number of experts.

        :type: `int`
        """
        return self.fft_padded_filters.shape[0]

    @property
    def n_sample_offsets(self) -> int:
        r"""
        Returns the number of offsets that are sampled within a patch.

        :type: `int`
        """
        if self.sample_offsets is not None:
            return self.sample_offsets.shape[0]
        else:
            return 1

    @property
    def padded_size(self) -> tuple[Any, ...]:
        r"""
        Returns the convolution pad size, i.e. ``2 * patch_shape - 1``: the
        size of the full linear convolution of a patch with a filter of the
        same shape, so that the response computed through the FFT does not
        wrap around.

        :type: (`int`, `int`)
        """
        pad_size = 2 * np.asarray(self.patch_shape) - 1
        return tuple(int(s) for s in pad_size)

    @property
    def search_shape(self) -> tuple[int, int]:
        r"""
        Returns the search shape (`patch_shape`).

        :type: (`int`, `int`)
        """
        return self.patch_shape

    def increment(
        self,
        images: Sequence[Image],
        shapes: Sequence[PointCloud],
        prefix: str = "",
        verbose: bool = False,
    ) -> None:
        r"""
        Increments the learned ensemble of convolution-based experts given a new
        set of training data.

        Parameters
        ----------
        images : `list` of `menpo.image.Image`
            The list of training images.
        shapes : `list` of `menpo.shape.PointCloud`
            The list of training shapes that correspond to the images.
        prefix : `str`, optional
            The prefix of the printed training progress.
        verbose : `bool`, optional
            If ``True``, then information about the training progress will be
            printed.
        """
        self._train(images, shapes, prefix=prefix, verbose=verbose, increment=True)

    @property
    def spatial_filter_images(self) -> list[Image]:
        r"""
        Returns a `list` of `n_experts` filter images on the spatial domain.

        :type: `list` of `menpo.image.Image`
        """
        filter_images: list[Image] = []
        for fft_padded_filter in self.fft_padded_filters:
            spatial_filter = np.real(ifft2(fft_padded_filter))
            spatial_filter = crop(spatial_filter, self.patch_shape)[:, ::-1, ::-1]
            filter_images.append(Image(spatial_filter))
        return filter_images

    @property
    def frequency_filter_images(self) -> list[Image]:
        r"""
        Returns a `list` of `n_experts` filter images on the frequency domain.

        :type: `list` of `menpo.image.Image`
        """
        filter_images: list[Image] = []
        for fft_padded_filter in self.fft_padded_filters:
            spatial_filter = np.real(ifft2(fft_padded_filter))
            spatial_filter = crop(spatial_filter, self.patch_shape)[:, ::-1, ::-1]
            frequency_filter = np.abs(fftshift(fft2(spatial_filter)))
            filter_images.append(Image(frequency_filter))
        return filter_images

    def _extract_patch(self, image: Image, landmark: PointCloud) -> NDArray[Any]:
        # Extract patch from image
        patch = np.asarray(
            image.extract_patches(
                landmark,
                patch_shape=self.patch_shape,
                sample_offsets=self.sample_offsets,
                as_single_array=True,
            )
        )
        # Reshape patch
        # patch: (offsets x ch) x h x w
        patch = patch.reshape((-1,) + patch.shape[-2:])
        # Normalise patch
        return self.patch_normalisation(patch)

    def _extract_patches(self, image: Image, shape: PointCloud) -> NDArray[Any]:
        # Obtain patch ensemble, the whole shape is used to extract patches
        # from all landmarks at once
        patches = np.asarray(
            image.extract_patches(
                shape,
                patch_shape=self.patch_shape,
                sample_offsets=self.sample_offsets,
                as_single_array=True,
            )
        )
        # Reshape patches
        # patches: n_patches x (n_offsets x n_channels) x height x width
        patches = patches.reshape((patches.shape[0], -1) + patches.shape[-2:])
        # Normalise patches
        return self.patch_normalisation(patches)

    def predict_response(self, image: Image, shape: PointCloud) -> NDArray[Any]:
        r"""
        Method for predicting the response of the experts on a given image. Note
        that the provided shape must have the same number of points as the
        number of experts.

        Parameters
        ----------
        image : `menpo.image.Image` or `subclass`
            The test image.
        shape : `menpo.shape.PointCloud`
            The shape that corresponds to the image from which the patches
            will be extracted.

        Returns
        -------
        response : ``(n_experts, 1, height, width)`` `ndarray`
            The response of each expert.
        """
        # Extract patches
        patches = self._extract_patches(image, shape)
        # Predict responses
        return fft_convolve2d_sum(
            patches, self.fft_padded_filters, fft_filter=True, axis=1
        )


class CorrelationFilterExpertEnsemble(ConvolutionBasedExpertEnsemble):
    r"""
    Class for defining an ensemble of correlation filter experts.

    Parameters
    ----------
    images : `list` of `menpo.image.Image`
        The `list` of training images.
    shapes : `list` of `menpo.shape.PointCloud`
        The `list` of training shapes that correspond to the images.
    icf_cls : `class`, optional
        The incremental correlation filter class. For example
        :map:`IncrementalCorrelationFilterThinWrapper`.
    patch_shape : (`int`, `int`), optional
        The shape of the patches that will be extracted around the landmarks.
        Those patches are used to train the experts.
    context_shape : (`int`, `int`), optional
        The context shape for the convolution.
    response_covariance : `int`, optional
        The covariance of the generated Gaussian response.
    patch_normalisation : `callable`, optional
        A normalisation function that will be applied on the extracted patches.
    cosine_mask : `bool`, optional
        If ``True``, then a cosine mask (Hanning function) will be applied on
        the extracted patches.
    sample_offsets : ``(n_offsets, n_dims)`` `ndarray` or ``None``, optional
        The offsets to sample from within a patch. So ``(0, 0)`` is the centre
        of the patch (no offset) and ``(1, 0)`` would be sampling the patch
        from 1 pixel up the first axis away from the centre. If ``None``,
        then no offsets are applied.
    prefix : `str`, optional
        The prefix of the printed progress information.
    verbose : `bool`, optional
        If ``True``, then information will be printed regarding the training
        progress.
    """

    def __init__(
        self,
        images: Sequence[Image],
        shapes: Sequence[PointCloud],
        icf_cls: Callable[
            [], IncrementalCorrelationFilterThinWrapper
        ] = IncrementalCorrelationFilterThinWrapper,
        patch_shape: tuple[int, int] = (17, 17),
        context_shape: tuple[int, int] = (34, 34),
        response_covariance: int = 3,
        patch_normalisation: Callable[..., Any] = channel_normalize_norm,
        cosine_mask: bool = True,
        sample_offsets: NDArray[Any] | None = None,
        prefix: str = "",
        verbose: bool = False,
    ) -> None:
        # TODO: check parameters?
        # Set parameters
        self._icf = icf_cls()
        self.patch_shape = patch_shape
        self.context_shape = context_shape
        self.response_covariance = response_covariance
        self.patch_normalisation = patch_normalisation
        self.cosine_mask = cosine_mask
        self.sample_offsets = sample_offsets

        # Generate cosine mask
        self._cosine_mask = generate_cosine_mask(self.context_shape)

        # Generate desired response, i.e. a Gaussian response with the
        # specified covariance centred at the middle of the patch
        self.response = generate_gaussian_response(
            self.patch_shape, self.response_covariance
        )[None, ...]

        # Train ensemble of correlation filter experts
        self._train(images, shapes, verbose=verbose, prefix=prefix)

    def _extract_patch(self, image: Image, landmark: PointCloud) -> NDArray[Any]:
        # Extract patch from image
        patch = np.asarray(
            image.extract_patches(
                landmark,
                patch_shape=self.context_shape,
                sample_offsets=self.sample_offsets,
                as_single_array=True,
            )
        )
        # Reshape patch
        # patch: (offsets x ch) x h x w
        patch = patch.reshape((-1,) + patch.shape[-2:])
        # Normalise patch
        patch = self.patch_normalisation(patch)
        if self.cosine_mask:
            # Apply cosine mask if required
            patch = self._cosine_mask * patch
        return patch

    def _train(
        self,
        images: Sequence[Image],
        shapes: Sequence[PointCloud],
        prefix: str = "",
        verbose: bool = False,
        increment: bool = False,
    ) -> None:
        # Define print_progress partial
        wrap = partial(
            print_progress,
            prefix="{}Training experts".format(prefix),
            end_with_newline=not prefix,
            verbose=verbose,
        )

        # If increment is False, we need to initialise/reset the ensemble of
        # experts
        if not increment:
            # Set number of images
            self.n_images = len(images)
        else:
            # Update number of images
            self.n_images += len(images)

        # Obtain total number of experts
        n_experts = shapes[0].n_points

        # Train ensemble of correlation filter experts
        fft_padded_filters: list[NDArray[Any]] = []
        cross_spectral_energies: list[NDArray[Any]] = []
        auto_spectral_energies: list[NDArray[Any]] = []
        for i in wrap(range(n_experts)):
            patches: list[NDArray[Any]] = []
            for image, shape in zip(images, shapes):
                # Select the appropriate landmark
                landmark = PointCloud([shape.points[i]])
                # Extract patch
                patch = self._extract_patch(image, landmark)
                # Add patch to the list
                patches.append(patch)

            if increment:
                # Increment correlation filter
                (
                    correlation_filter,
                    cross_spectral_energy,
                    auto_spectral_energy,
                ) = self._icf.increment(
                    self.cross_spectral_energies[i],
                    self.auto_spectral_energies[i],
                    patches,
                    self.response,
                )
            else:
                # Train correlation filter
                (
                    correlation_filter,
                    cross_spectral_energy,
                    auto_spectral_energy,
                ) = self._icf.train(patches, self.response)

            # Pad filter with zeros
            padded_filter = pad(correlation_filter, self.padded_size)
            # Compute fft of padded filter
            fft_padded_filter = fft2(padded_filter)
            # Add fft padded filter to list
            fft_padded_filters.append(fft_padded_filter)
            cross_spectral_energies.append(cross_spectral_energy)
            auto_spectral_energies.append(auto_spectral_energy)

        # Turn list into ndarray
        self.fft_padded_filters = np.asarray(fft_padded_filters)
        self.cross_spectral_energies = np.asarray(cross_spectral_energies)
        self.auto_spectral_energies = np.asarray(auto_spectral_energies)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # an ensemble pickled before the spectral energies were named for what they are kept the cross spectral
        # energy (sXY) as `auto_correlations` and the auto spectral energy (sXX) as `cross_correlations`
        if "auto_correlations" in state:
            state["cross_spectral_energies"] = state.pop("auto_correlations")
        if "cross_correlations" in state:
            state["auto_spectral_energies"] = state.pop("cross_correlations")
        self.__dict__.update(state)

    def __str__(self) -> str:
        cls_str = r"""Ensemble of Correlation Filter Experts
 - {n_experts} experts
 - {icf_cls} class
 - Patch shape: {patch_height} x {patch_width}
 - Patch normalisation: {patch_norm}
 - Context shape: {context_height} x {context_width}
 - Cosine mask: {cosine_mask}""".format(
            n_experts=self.n_experts,
            icf_cls=name_of_callable(self._icf),
            patch_height=self.patch_shape[0],
            patch_width=self.patch_shape[1],
            patch_norm=name_of_callable(self.patch_normalisation),
            context_height=self.context_shape[0],
            context_width=self.context_shape[1],
            cosine_mask=self.cosine_mask,
        )
        return cls_str


def generate_gaussian_response(
    patch_shape: Sequence[Any], response_covariance: int
) -> NDArray[Any]:
    r"""
    Method that generates a Gaussian response (probability density function)
    given the desired shape and a covariance value.

    Parameters
    ----------
    patch_shape : (`int`, `int`), optional
        The shape of the response.
    response_covariance : `int`, optional
        The covariance of the generated Gaussian response.

    Returns
    -------
    pdf : ``(patch_height, patch_width)`` `ndarray`
        The generated response.
    """
    grid = build_grid(patch_shape)
    mvn = multivariate_normal(mean=np.zeros(2), cov=response_covariance)
    return mvn.pdf(grid)


def generate_cosine_mask(patch_shape: Sequence[Any]) -> NDArray[Any]:
    r"""
    Function that generates a cosine mask (Hanning window).

    Parameters
    ----------
    patch_shape : (`int`, `int`), optional
        The shape of the mask.

    Returns
    -------
    mask : ``(patch_height, patch_width)`` `ndarray`
        The generated Hanning window.
    """
    cy = np.hanning(patch_shape[0])
    cx = np.hanning(patch_shape[1])
    return cy[..., None].dot(cx[None, ...])
