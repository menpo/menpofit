from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.fft import fft2, ifft2, ifftshift

from menpofit.math.fft_utils import pad, crop

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from menpofit.math.fft_utils import PadMode


def mosse(
    X: NDArray[Any],
    y: NDArray[Any],
    l: float = 0.01,
    boundary: PadMode = "constant",
    crop_filter: bool = True,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Minimum Output Sum of Squared Errors (MOSSE) filter.

    Parameters
    ----------
    X : ``(n_images, n_channels, image_h, image_w)`` `ndarray`
        The training images.
    y : ``(1, response_h, response_w)`` `ndarray`
        The desired response.
    l : `float`, optional
        Regularization parameter.
    boundary : ``{'constant', 'symmetric'}``, optional
        Determines how the image is padded.
    crop_filter : `bool`, optional
        If ``True``, the shape of the MOSSE filter is the same as the shape
        of the desired response. If ``False``, the filter's shape is equal to:
        ``X[0].shape + y.shape - 1``

    Returns
    -------
    f : ``(1, response_h, response_w)`` `ndarray`
        Minimum Output Sum od Squared Errors (MOSSE) filter associated to
        the training images.
    sXY : ``(N,)`` `ndarray`
        The auto-correlation array, where
        ``N = (image_h+response_h-1) * (image_w+response_w-1) * n_channels``.
    sXX : ``(N, N)`` `ndarray`
        The cross-correlation array, where
        ``N = (image_h+response_h-1) * (image_w+response_w-1) * n_channels``.

    References
    ----------
    .. [1] D. S. Bolme, J. R. Beveridge, B. A. Draper, and Y. M. Lui. "Visual
        Object Tracking using Adaptive Correlation Filters", IEEE Proceedings
        of International Conference on Computer Vision and Pattern Recognition
        (CVPR), 2010.
    """
    # number of images, number of channels, height and width
    n, k, hx, wx = X.shape

    # height and width of desired responses
    _, hy, wy = y.shape
    y_shape = (hy, wy)

    # extended shape
    ext_h = hx + hy - 1
    ext_w = wx + wy - 1
    ext_shape = (ext_h, ext_w)

    # extend desired response
    ext_y = pad(y, ext_shape)
    # fft of extended desired response
    fft_ext_y = fft2(ext_y)

    # auto and cross spectral energy matrices
    sXX: NDArray[Any] | int = 0
    sXY: NDArray[Any] | int = 0
    # for each training image and desired response
    for x in X:
        # extend image
        ext_x = pad(x, ext_shape, boundary=boundary)
        # fft of extended image
        fft_ext_x = fft2(ext_x)

        # update auto and cross spectral energy matrices
        sXX += fft_ext_x.conj() * fft_ext_x
        sXY += fft_ext_x.conj() * fft_ext_y

    assert not isinstance(sXX, int) and not isinstance(sXY, int)  # X is not empty
    # compute desired correlation filter
    fft_ext_f = sXY / (sXX + l)
    # reshape extended filter to extended image shape
    fft_ext_f = fft_ext_f.reshape((k, ext_h, ext_w))

    # compute extended filter inverse fft
    filt = np.real(ifftshift(ifft2(fft_ext_f), axes=(-2, -1)))

    if crop_filter:
        # crop extended filter to match desired response shape
        filt = crop(filt, y_shape)

    return filt, sXY, sXX


def imosse(
    A: NDArray[Any],
    B: NDArray[Any],
    n_ab: float,
    X: NDArray[Any],
    y: NDArray[Any],
    l: float = 0.01,
    boundary: PadMode = "constant",
    crop_filter: bool = True,
    f: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Incremental Minimum Output Sum of Squared Errors (iMOSSE) filter.

    Parameters
    ----------
    A : ``(N,)`` `ndarray`
        The current auto-correlation array, where
        ``N = (patch_h+response_h-1) * (patch_w+response_w-1) * n_channels``.
    B : ``(N, N)`` `ndarray`
        The current cross-correlation array, where
        ``N = (patch_h+response_h-1) * (patch_w+response_w-1) * n_channels``.
    n_ab : `int`
        The current number of images.
    X : ``(n_images, n_channels, image_h, image_w)`` `ndarray`
        The training images (patches).
    y : ``(1, response_h, response_w)`` `ndarray`
        The desired response.
    l : `float`, optional
        Regularization parameter.
    boundary : ``{'constant', 'symmetric'}``, optional
        Determines how the image is padded.
    crop_filter : `bool`, optional
        If ``True``, the shape of the MOSSE filter is the same as the shape
        of the desired response. If ``False``, the filter's shape is equal to:
        ``X[0].shape + y.shape - 1``
    f : ``[0, 1]`` `float`, optional
        Forgetting factor that weights the relative contribution of new
        samples vs old samples. If ``1.0``, all samples are weighted equally.
        If ``<1.0``, more emphasis is put on the new samples.

    Returns
    -------
    f : ``(1, response_h, response_w)`` `ndarray`
        Minimum Output Sum od Squared Errors (MOSSE) filter associated to
        the training images.
    sXY : ``(N,)`` `ndarray`
        The auto-correlation array, where
        ``N = (image_h+response_h-1) * (image_w+response_w-1) * n_channels``.
    sXX : ``(N, N)`` `ndarray`
        The cross-correlation array, where
        ``N = (image_h+response_h-1) * (image_w+response_w-1) * n_channels``.

    References
    ----------
    .. [1] D. S. Bolme, J. R. Beveridge, B. A. Draper, and Y. M. Lui. "Visual
        Object Tracking using Adaptive Correlation Filters", IEEE Proceedings
        of International Conference on Computer Vision and Pattern Recognition
        (CVPR), 2010.
    """
    # number of images; number of channels, height and width
    n_x, k, hz, wz = X.shape

    # height and width of desired responses
    _, hy, wy = y.shape
    y_shape = (hy, wy)

    # multiply the number of samples used to produce the auto and cross
    # spectral energy matrices A and B by forgetting factor
    n_ab *= f
    # total number of samples
    n = n_ab + n_x
    # compute weighting factors
    nu_ab = n_ab / n
    nu_x = n_x / n

    # extended shape
    ext_h = hz + hy - 1
    ext_w = wz + wy - 1
    ext_shape = (ext_h, ext_w)

    # extend desired response
    ext_y = pad(y, ext_shape)
    # fft of extended desired response
    fft_ext_y = fft2(ext_y)

    # extend images
    ext_X = pad(X, ext_shape, boundary=boundary)

    # auto and cross spectral energy matrices
    sXX: NDArray[Any] | int = 0
    sXY: NDArray[Any] | int = 0
    # for each training image and desired response
    for ext_x in ext_X:
        # fft of extended image
        fft_ext_x = fft2(ext_x)

        # update auto and cross spectral energy matrices
        sXX += fft_ext_x.conj() * fft_ext_x
        sXY += fft_ext_x.conj() * fft_ext_y

    # combine old and new auto and cross spectral energy matrices
    sXY = nu_ab * A + nu_x * sXY
    sXX = nu_ab * B + nu_x * sXX
    assert not isinstance(sXX, int) and not isinstance(sXY, int)  # X is not empty
    # compute desired correlation filter
    fft_ext_f = sXY / (sXX + l)
    # reshape extended filter to extended image shape
    fft_ext_f = fft_ext_f.reshape((k, ext_h, ext_w))

    # compute filter inverse fft
    filt = np.real(ifftshift(ifft2(fft_ext_f), axes=(-2, -1)))

    if crop_filter:
        # crop extended filter to match desired response shape
        filt = crop(filt, y_shape)

    return filt, sXY, sXX


def mccf(
    X: NDArray[Any],
    y: NDArray[Any],
    l: float = 0.01,
    boundary: PadMode = "constant",
    crop_filter: bool = True,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Multi-Channel Correlation Filter (MCCF).

    Parameters
    ----------
    X : ``(n_images, n_channels, image_h, image_w)`` `ndarray`
        The training images.
    y : ``(1, response_h, response_w)`` `ndarray`
        The desired response.
    l : `float`, optional
        Regularization parameter.
    boundary : ``{'constant', 'symmetric'}``, optional
        Determines how the image is padded.
    crop_filter : `bool`, optional
        If ``True``, the shape of the MOSSE filter is the same as the shape
        of the desired response. If ``False``, the filter's shape is equal to:
        ``X[0].shape + y.shape - 1``

    Returns
    -------
    f : ``(1, response_h, response_w)`` `ndarray`
        Multi-Channel Correlation Filter (MCCF) filter associated to the
        training images.
    sXY : ``(n_channels, ext_h, ext_w)`` `ndarray`
        The cross spectral energy ``sum_n conj(X_n) Y`` at every frequency,
        where ``ext_h = image_h + response_h - 1`` and
        ``ext_w = image_w + response_w - 1``.
    sXX : ``(n_channels, n_channels, ext_h, ext_w)`` `ndarray`
        The auto spectral energy ``sum_n conj(X_n) X_n^T`` at every
        frequency: one ``n_channels x n_channels`` matrix per frequency.

    References
    ----------
    .. [1] H. K. Galoogahi, T. Sim, and Simon Lucey. "Multi-Channel
        Correlation Filters". IEEE Proceedings of International Conference on
        Computer Vision (ICCV), 2013.
    """
    # number of images; number of channels, height and width
    n, k, hx, wx = X.shape

    # height and width of desired responses
    _, hy, wy = y.shape
    y_shape = (hy, wy)

    # extended shape
    ext_h = hx + hy - 1
    ext_w = wx + wy - 1
    ext_shape = (ext_h, ext_w)

    # extend desired response
    ext_y = pad(y, ext_shape)
    # fft of extended desired response
    fft_ext_y = fft2(ext_y)

    # extend images
    ext_X = pad(X, ext_shape, boundary=boundary)

    # auto and cross spectral energies: at every frequency, sXX is the
    # k x k matrix sum_n conj(x_n) x_n^T and sXY the k vector sum_n conj(x_n) y
    sXX = np.zeros((k, k, ext_h, ext_w), dtype=complex)
    sXY = np.zeros((k, ext_h, ext_w), dtype=complex)
    # for each training image and desired response
    for ext_x in ext_X:
        # fft of extended image
        fft_ext_x = fft2(ext_x)
        conj_fft_ext_x = fft_ext_x.conj()

        # update auto and cross spectral energies
        sXX += conj_fft_ext_x[:, None] * fft_ext_x[None]
        sXY += conj_fft_ext_x * fft_ext_y

    # solve ext_h * ext_w independent k x k linear systems (with
    # regularization) to obtain desired extended multi-channel correlation
    # filter
    fft_ext_f = _solve_per_frequency(sXX, sXY, l)

    # compute filter inverse fft
    filt = np.real(ifftshift(ifft2(fft_ext_f), axes=(-2, -1)))

    if crop_filter:
        # crop extended filter to match desired response shape
        filt = crop(filt, y_shape)

    return filt, sXY, sXX


def imccf(
    A: NDArray[Any],
    B: NDArray[Any],
    n_ab: float,
    X: NDArray[Any],
    y: NDArray[Any],
    l: float = 0.01,
    boundary: PadMode = "constant",
    crop_filter: bool = True,
    f: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Incremental Multi-Channel Correlation Filter (MCCF)

    Parameters
    ----------
    A : ``(n_channels, ext_h, ext_w)`` `ndarray`
        The current cross spectral energy ``sXY``, as returned by :map:`mccf`
        or :map:`imccf`.
    B : ``(n_channels, n_channels, ext_h, ext_w)`` `ndarray`
        The current auto spectral energy ``sXX``, as returned by :map:`mccf`
        or :map:`imccf`.
    n_ab : `int`
        The current number of images.
    X : ``(n_images, n_channels, image_h, image_w)`` `ndarray`
        The training images (patches).
    y : ``(1, response_h, response_w)`` `ndarray`
        The desired response.
    l : `float`, optional
        Regularization parameter.
    boundary : ``{'constant', 'symmetric'}``, optional
        Determines how the image is padded.
    crop_filter : `bool`, optional
        If ``True``, the shape of the MOSSE filter is the same as the shape
        of the desired response. If ``False``, the filter's shape is equal to:
        ``X[0].shape + y.shape - 1``
    f : ``[0, 1]`` `float`, optional
        Forgetting factor that weights the relative contribution of new
        samples vs old samples. If ``1.0``, all samples are weighted equally.
        If ``<1.0``, more emphasis is put on the new samples.

    Returns
    -------
    f : ``(1, response_h, response_w)`` `ndarray`
        Multi-Channel Correlation Filter (MCCF) filter associated to the
        training images.
    sXY : ``(n_channels, ext_h, ext_w)`` `ndarray`
        The cross spectral energy ``sum_n conj(X_n) Y`` at every frequency,
        where ``ext_h = image_h + response_h - 1`` and
        ``ext_w = image_w + response_w - 1``.
    sXX : ``(n_channels, n_channels, ext_h, ext_w)`` `ndarray`
        The auto spectral energy ``sum_n conj(X_n) X_n^T`` at every
        frequency: one ``n_channels x n_channels`` matrix per frequency.

    References
    ----------
    .. [1] D. S. Bolme, J. R. Beveridge, B. A. Draper, and Y. M. Lui. "Visual
        Object Tracking using Adaptive Correlation Filters", IEEE Proceedings
        of International Conference on Computer Vision and Pattern Recognition
        (CVPR), 2010.
    .. [2] H. K. Galoogahi, T. Sim, and Simon Lucey. "Multi-Channel
        Correlation Filters". IEEE Proceedings of International Conference on
        Computer Vision (ICCV), 2013.
    """
    # number of images; number of channels, height and width
    n_x, k, hz, wz = X.shape

    # height and width of desired responses
    _, hy, wy = y.shape
    y_shape = (hy, wy)

    # multiply the number of samples used to produce the auto and cross
    # spectral energy matrices A and B by forgetting factor
    n_ab *= f
    # total number of samples
    n = n_ab + n_x
    # compute weighting factors
    nu_ab = n_ab / n
    nu_x = n_x / n

    # extended shape
    ext_h = hz + hy - 1
    ext_w = wz + wy - 1
    ext_shape = (ext_h, ext_w)

    # extend desired response
    ext_y = pad(y, ext_shape)
    # fft of extended desired response
    fft_ext_y = fft2(ext_y)

    # extend images
    ext_X = pad(X, ext_shape, boundary=boundary)

    # auto and cross spectral energies: at every frequency, sXX is the
    # k x k matrix sum_n conj(x_n) x_n^T and sXY the k vector sum_n conj(x_n) y
    sXX = np.zeros((k, k, ext_h, ext_w), dtype=complex)
    sXY = np.zeros((k, ext_h, ext_w), dtype=complex)
    # for each training image and desired response
    for ext_x in ext_X:
        # fft of extended image
        fft_ext_x = fft2(ext_x)
        conj_fft_ext_x = fft_ext_x.conj()

        # update auto and cross spectral energies
        sXX += conj_fft_ext_x[:, None] * fft_ext_x[None]
        sXY += conj_fft_ext_x * fft_ext_y

    # combine old and new auto and cross spectral energy matrices
    sXY = nu_ab * A + nu_x * sXY
    sXX = nu_ab * B + nu_x * sXX
    # solve ext_h * ext_w independent k x k linear systems (with
    # regularization) to obtain desired extended multi-channel correlation
    # filter
    fft_ext_f = _solve_per_frequency(sXX, sXY, l)

    # compute filter inverse fft
    filt = np.real(ifftshift(ifft2(fft_ext_f), axes=(-2, -1)))
    if crop_filter:
        # crop extended filter to match desired response shape
        filt = crop(filt, y_shape)

    return filt, sXY, sXX


def _solve_per_frequency(
    sXX: NDArray[Any], sXY: NDArray[Any], l: float
) -> NDArray[Any]:
    r"""
    Solves ``(sXX[:, :, u, v] + l * I) f[:, u, v] = sXY[:, u, v]`` for every
    frequency ``(u, v)``: the block diagonal system of the multi-channel
    correlation filter, as a batch of independent ``k x k`` systems.

    Parameters
    ----------
    sXX : ``(n_channels, n_channels, ext_h, ext_w)`` `ndarray`
        The auto spectral energy.
    sXY : ``(n_channels, ext_h, ext_w)`` `ndarray`
        The cross spectral energy.
    l : `float`
        Regularization parameter.

    Returns
    -------
    fft_ext_f : ``(n_channels, ext_h, ext_w)`` `ndarray`
        The extended filter in the frequency domain.
    """
    k = sXY.shape[0]
    # frequencies first, channels last: (ext_h, ext_w, k, k) and (ext_h, ext_w, k, 1)
    A = np.moveaxis(sXX, (0, 1), (-2, -1)) + l * np.eye(k)
    b = np.moveaxis(sXY, 0, -1)[..., None]
    return np.moveaxis(np.linalg.solve(A, b)[..., 0], -1, 0)
