from __future__ import annotations

from typing import Any, Literal, Protocol, TYPE_CHECKING, cast, overload

import warnings
import numpy as np
from functools import wraps

from menpo.feature.base import rebuild_feature_image

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from numpy.typing import NDArray
    from menpo.image import Image

try:
    # try importing pyfftw
    from pyfftw.interfaces.numpy_fft import fft2, ifft2, fftshift, ifftshift

    try:
        # try calling fft2 on a 4-dimensional array (this is known to have
        # problem in some linux distributions)
        fft2(np.zeros((1, 1, 1, 1)))
    except RuntimeError:
        warnings.warn(
            "pyfftw is known to be buggy on your system, numpy.fft "
            "will be used instead. Consequently, all algorithms "
            "using ffts will be running at a slower speed.",
            RuntimeWarning,
        )
        from numpy.fft import fft2, ifft2, fftshift, ifftshift
except ImportError:
    warnings.warn(
        "pyfftw is not installed on your system, numpy.fft will be "
        "used instead. Consequently, all algorithms using ffts "
        "will be running at a slower speed. Consider installing "
        "pyfftw (pip install pyfftw) to speed up your ffts.",
        ImportWarning,
    )
    from numpy.fft import fft2, ifft2, fftshift, ifftshift


PadMode = Literal["constant", "symmetric"]


# TODO: Document me!
def pad(
    pixels: NDArray[Any],
    ext_shape: NDArray[Any] | Sequence[int],
    boundary: PadMode = "constant",
) -> NDArray[Any]:
    r""" """
    h, w = pixels.shape[-2:]

    h_margin = (ext_shape[0] - h) // 2
    w_margin = (ext_shape[1] - w) // 2

    h_margin2 = h_margin
    if h + 2 * h_margin < ext_shape[0]:
        h_margin += 1

    w_margin2 = w_margin
    if w + 2 * w_margin < ext_shape[1]:
        w_margin += 1

    pad_width: list[tuple[int, int]] = []
    for _ in pixels.shape[:-2]:
        pad_width.append((0, 0))
    pad_width += [(h_margin, h_margin2), (w_margin, w_margin2)]
    return np.pad(pixels, tuple(pad_width), mode=boundary)


# TODO: Document me!
def crop(pixels: NDArray[Any], shape: NDArray[Any] | Sequence[Any]) -> NDArray[Any]:
    r""" """
    h, w = pixels.shape[-2:]

    h_margin = (h - shape[0]) // 2
    w_margin = (w - shape[1]) // 2

    h_corrector = 1 if np.remainder(h - shape[0], 2) != 0 else 0
    w_corrector = 1 if np.remainder(w - shape[1], 2) != 0 else 0

    # explicit end indices: with a margin of 0 the old "...: -margin" slice was [...:-0], i.e. empty
    top, left = h_margin + h_corrector, w_margin + w_corrector
    return pixels[..., top : top + shape[0], left : left + shape[1]]


# TODO: Document me!
class _NdConvolution(Protocol):
    @overload
    def __call__(
        self, image: NDArray[Any], filter: NDArray[Any], *args: Any, **kwargs: Any
    ) -> NDArray[Any]: ...

    @overload
    def __call__(
        self, image: Image, filter: Image | NDArray[Any], *args: Any, **kwargs: Any
    ) -> Image: ...


def ndconvolution(wrapped: Callable[..., NDArray[Any]]) -> _NdConvolution:
    r""" """

    @wraps(wrapped)
    def wrapper(
        image: Image | NDArray[Any],
        filter: Image | NDArray[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Image | NDArray[Any]:
        if not isinstance(image, np.ndarray) and not isinstance(filter, np.ndarray):
            # Both image and filter are menpo images
            feature = wrapped(image.pixels, filter.pixels, *args, **kwargs)
            return rebuild_feature_image(image, feature)
        elif not isinstance(image, np.ndarray):
            # Image is menpo image
            feature = wrapped(image.pixels, filter, *args, **kwargs)
            return rebuild_feature_image(image, feature)
        elif not isinstance(filter, np.ndarray):
            # filter is menpo image
            return wrapped(image, filter, *args, **kwargs)
        else:
            return wrapped(image, filter, *args, **kwargs)

    return cast(_NdConvolution, wrapper)


def _fft_convolve(
    x: NDArray[Any],
    f: NDArray[Any],
    mode: str,
    boundary: PadMode,
    fft_filter: bool,
    filter_shape: Sequence[int] | None,
    reduce: Callable[[NDArray[Any]], NDArray[Any]],
) -> NDArray[Any]:
    r"""
    Shared implementation of :func:`fft_convolve2d` and
    :func:`fft_convolve2d_sum`. The circular convolution of the padded image and
    the padded filter is computed on an extended grid, rotated so that its first
    element is the first element of the linear ``'full'`` convolution, and then
    cut with the conventions of `scipy.signal.convolve`.
    """
    if mode not in ("full", "same", "valid"):
        raise ValueError(
            "mode={}, is not supported. The only supported "
            "modes are: 'full', 'same' and 'valid'.".format(mode)
        )
    # shapes as (rows, columns) of python ints
    xh, xw = int(x.shape[-2]), int(x.shape[-1])
    if fft_filter:
        # the filter is given on the frequency domain: its spatial shape is
        # only known if the caller says so
        eh, ew = int(f.shape[-2]), int(f.shape[-1])
        fft_ext_f = f
    else:
        filter_shape = (int(f.shape[-2]), int(f.shape[-1]))
        # linear convolution needs x + f - 1 samples per axis to avoid wrapping
        eh, ew = xh + filter_shape[0] - 1, xw + filter_shape[1] - 1
        fft_ext_f = fft2(pad(f, (eh, ew)))

    # extend image and compute the extended convolution in the Fourier domain
    ext_x = pad(x, (eh, ew), boundary=boundary)
    ext_c = np.real(ifft2(reduce(fft_ext_f * fft2(ext_x))))

    def offset(ext: int, size: int) -> int:
        # offset of an array of the given size centred by `pad` in ext samples
        # (`pad` puts the odd extra sample before the array)
        return ext - size - (ext - size) // 2

    if filter_shape is None:
        if mode != "same":
            raise ValueError(
                "mode={} with fft_filter=True needs the spatial filter_shape".format(
                    mode
                )
            )
        # an odd filter centred with `pad` has its centre tap at ext // 2
        fh, fw = 1, 1  # unused below: 'same' only
        anchor_h, anchor_w = eh // 2, ew // 2
    else:
        fh, fw = int(filter_shape[0]), int(filter_shape[1])
        # the tap that scipy's 'same' mode aligns with each output pixel
        anchor_h = offset(eh, fh) + (fh - 1) // 2
        anchor_w = offset(ew, fw) + (fw - 1) // 2
    # rotate so that index 0 is the output aligned with x[0, 0] in 'same' mode
    shift = (-(offset(eh, xh) + anchor_h), -(offset(ew, xw) + anchor_w))
    ext_c = np.roll(ext_c, shift, axis=(-2, -1))

    if mode == "same":
        return ext_c[..., :xh, :xw]
    # rotate back to the start of the 'full' convolution
    ext_c = np.roll(ext_c, ((fh - 1) // 2, (fw - 1) // 2), axis=(-2, -1))
    if mode == "full":
        return ext_c[..., : xh + fh - 1, : xw + fw - 1]
    # valid
    return ext_c[..., fh - 1 : xh, fw - 1 : xw]


@ndconvolution
def fft_convolve2d(
    x: NDArray[Any],
    f: NDArray[Any],
    mode: str = "same",
    boundary: PadMode = "constant",
    fft_filter: bool = False,
    filter_shape: Sequence[int] | None = None,
) -> NDArray[Any]:
    r"""
    Performs fast 2d convolution in the frequency domain convolving each image
    channel with its corresponding filter channel.

    With ``boundary='constant'`` the result equals
    ``scipy.signal.fftconvolve(x, f, mode=mode, axes=(-2, -1))``: ``'full'``
    has shape ``x + f - 1``, ``'same'`` the shape of ``x`` and ``'valid'``
    ``x - f + 1``. With ``boundary='symmetric'`` the image is first extended
    by mirroring instead of with zeros.

    Parameters
    ----------
    x : ``(channels, height, width)`` `ndarray`
        Image.
    f : ``(channels, height, width)`` `ndarray`
        Filter.
    mode : str {`full`, `same`, `valid`}, optional
        Determines the shape of the resulting convolution.
    boundary: str {`constant`, `symmetric`}, optional
        Determines how the image is padded.
    fft_filter: `bool`, optional
        If `True`, the filter is assumed to be defined on the frequency
        domain, i.e. to be ``fft2(pad(spatial_filter, ext_shape))``, and the
        convolution is computed on its ``ext_shape`` grid. For an exact linear
        convolution ``ext_shape`` must be at least ``x + filter_shape - 1``
        (``x + filter_shape // 2`` suffices for ``'same'`` with the
        ``'constant'`` boundary). If `False` the filter is assumed to be
        defined on the spatial domain.
    filter_shape: ``(int, int)`` or ``None``, optional
        The spatial shape of the filter when ``fft_filter=True`` (ignored
        otherwise). Required for the ``'full'`` and ``'valid'`` modes; if
        ``None`` in ``'same'`` mode the spatial filter is assumed to have odd
        size, so that its centre is at ``ext_shape // 2``.

    Returns
    -------
    c: ``(channels, height, width)`` `ndarray`
        Result of convolving each image channel with its corresponding
        filter channel.
    """
    return _fft_convolve(x, f, mode, boundary, fft_filter, filter_shape, _identity)


def _identity(a: NDArray[Any]) -> NDArray[Any]:
    return a


@ndconvolution
def fft_convolve2d_sum(
    x: NDArray[Any],
    f: NDArray[Any],
    mode: str = "same",
    boundary: PadMode = "constant",
    fft_filter: bool = False,
    axis: int = 0,
    keepdims: bool = True,
    filter_shape: Sequence[int] | None = None,
) -> NDArray[Any]:
    r"""
    Performs fast 2d convolution in the frequency domain convolving each image
    channel with its corresponding filter channel and summing across the
    channel axis.

    The shapes of the modes and the meaning of ``fft_filter`` and
    ``filter_shape`` are those of :func:`fft_convolve2d`.

    Parameters
    ----------
    x : ``(channels, height, width)`` `ndarray`
        Image.
    f : ``(channels, height, width)`` `ndarray`
        Filter.
    mode : str {`full`, `same`, `valid`}, optional
        Determines the shape of the resulting convolution.
    boundary: str {`constant`, `symmetric`}, optional
        Determines how the image is padded.
    fft_filter: `bool`, optional
        If `True`, the filter is assumed to be defined on the frequency
        domain (see :func:`fft_convolve2d`). If `False` the filter is assumed
        to be defined on the spatial domain.
    axis : `int`, optional
        The axis across to which the summation is performed.
    keepdims: `boolean`, optional
        If `True` the number of dimensions of the result is the same as the
        number of dimensions of the filter. If `False` the channel dimension
        is lost in the result.
    filter_shape: ``(int, int)`` or ``None``, optional
        The spatial shape of the filter when ``fft_filter=True``.

    Returns
    -------
    c: ``(1, height, width)`` `ndarray`
        Result of convolving each image channel with its corresponding
        filter channel and summing across the channel axis.
    """

    def reduce(a: NDArray[Any]) -> NDArray[Any]:
        summed: NDArray[Any] = np.sum(a, axis=axis)
        return np.expand_dims(summed, axis) if keepdims else summed

    return _fft_convolve(x, f, mode, boundary, fft_filter, filter_shape, reduce)
