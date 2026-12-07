r"""The terms of a 3DMM fit: residuals and their Jacobians.

Each term gives its residual :math:`r` and the Jacobian
:math:`A = \partial r / \partial \theta` of each block of parameters it depends
on, for :class:`~menpofit.morphable_model.algorithm.system.NormalEquations`. The blocks are ``"shape"`` (the shape model's
normalised weights) and ``"camera"`` (an update of the camera, see
:func:`~menpofit.morphable_model.derivatives.update_camera`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg

from menpofit.morphable_model.derivatives import (
    d_projection_d_camera_parameters,
    d_projection_d_shape_parameters,
)

if TYPE_CHECKING:
    from menpo.image import Image
    from menpo3d.camera import OrthographicCamera
    from numpy.typing import NDArray


def _projected(
    camera: OrthographicCamera, points_in_view: NDArray[Any]
) -> NDArray[Any]:
    # (row, column) in the image
    return camera.projection_transform.apply(points_in_view)[:, :2]


def data_term(
    camera: OrthographicCamera,
    points_in_view: NDArray[Any],
    shape_basis: NDArray[Any],
    model_texture: NDArray[Any],
    image: Image,
    image_gradient: Image,
    with_focal_length: bool = False,
) -> tuple[NDArray[Any], dict[str, NDArray[Any]]]:
    r"""The difference between the model's texture and the image, at points on the model.

    The residual is :math:`t - I(W(\theta))`: the model's texture :math:`t` at
    points on its surface, less the image at their projections :math:`W`. The
    image is linearised by its gradient, so the Jacobian is
    :math:`-\nabla I \, \partial W / \partial \theta`.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    points_in_view : ``(n_samples, 3)`` `ndarray`
        The points with the camera's view transform applied.
    shape_basis : ``(n_samples, 3, n_shape)`` `ndarray`
        The shape basis at the points.
    model_texture : ``(n_channels, n_samples)`` `ndarray`
        The model's texture at the points.
    image : `menpo.image.Image`
        The image, of ``n_channels`` channels.
    image_gradient : `menpo.image.Image`
        The image's gradient, as :func:`menpo.feature.gradient` gives it: the
        row derivatives of every channel, then the column derivatives.
    with_focal_length : `bool`, optional
        Whether the camera update has a focal length.

    Returns
    -------
    residual : ``(n_channels * n_samples,)`` `ndarray`
        Channel by channel.
    jacobians : `dict`
        ``"shape"``: ``(n_channels * n_samples, n_shape)``, ``"camera"``:
        ``(n_channels * n_samples, n_camera)``.
    """
    projected = _projected(camera, points_in_view)
    values = image.sample(projected)
    n_channels = values.shape[0]
    if model_texture.shape != values.shape:
        raise ValueError(
            f"Expected the model's texture to be {values.shape}, not {model_texture.shape}"
        )
    # (2, n_channels, n_samples): the row then the column derivative
    gradient = image_gradient.sample(projected).reshape(2, n_channels, -1)

    def steepest_descent(dW_dp: NDArray[Any]) -> NDArray[Any]:
        # (n_samples, n_params, 2) -> (n_channels * n_samples, n_params)
        return np.einsum("kcn,npk->cnp", gradient, dW_dp).reshape(-1, dW_dp.shape[1])

    residual = (model_texture - values).ravel()
    return residual, {
        "shape": -steepest_descent(
            d_projection_d_shape_parameters(camera, points_in_view, shape_basis)
        ),
        "camera": -steepest_descent(
            d_projection_d_camera_parameters(camera, points_in_view, with_focal_length)
        ),
    }


def landmark_term(
    camera: OrthographicCamera,
    points_in_view: NDArray[Any],
    shape_basis: NDArray[Any],
    landmarks: NDArray[Any],
    with_focal_length: bool = False,
) -> tuple[NDArray[Any], dict[str, NDArray[Any]]]:
    r"""The difference between the projected model landmarks and the image landmarks.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    points_in_view : ``(n_landmarks, 3)`` `ndarray`
        The model's landmarks with the camera's view transform applied.
    shape_basis : ``(n_landmarks, 3, n_shape)`` `ndarray`
        The shape basis at the landmarks.
    landmarks : ``(n_landmarks, 2)`` `ndarray`
        The landmarks in the image, (row, column).
    with_focal_length : `bool`, optional
        Whether the camera update has a focal length.

    Returns
    -------
    residual : ``(n_landmarks * 2,)`` `ndarray`
        The (row, column) difference of each landmark in turn.
    jacobians : `dict`
        ``"shape"``: ``(n_landmarks * 2, n_shape)``, ``"camera"``:
        ``(n_landmarks * 2, n_camera)``.
    """
    if landmarks.shape != (len(points_in_view), 2):
        raise ValueError(
            f"Expected {len(points_in_view)} landmarks of 2 coordinates, not {landmarks.shape}"
        )

    def per_coordinate(dW_dp: NDArray[Any]) -> NDArray[Any]:
        # (n_landmarks, n_params, 2) -> (n_landmarks * 2, n_params)
        return dW_dp.transpose(0, 2, 1).reshape(-1, dW_dp.shape[1])

    residual = (_projected(camera, points_in_view) - landmarks).ravel()
    return residual, {
        "shape": per_coordinate(
            d_projection_d_shape_parameters(camera, points_in_view, shape_basis)
        ),
        "camera": per_coordinate(
            d_projection_d_camera_parameters(camera, points_in_view, with_focal_length)
        ),
    }


class ProjectOut:
    r"""The projection onto the orthogonal complement of a basis's span.

    :math:`P = I - U (U^T U)^{-1} U^T`: the basis need not be orthonormal, as
    a texture basis sampled at a few points is not. The small Gram matrix
    :math:`U^T U` is factorised once (Cholesky; a least-squares solve if it is
    not positive definite), so a projection costs two products with the
    basis. A ``float32`` basis's Gram matrix is formed in ``float32`` (twice as
    fast) unless the factor shows its conditioning, once its columns are
    scaled to unit norm, would cost more than about ``1e-4`` relative accuracy:
    then the basis is taken in double precision.

    Parameters
    ----------
    basis : ``(n, n_components)`` `ndarray`
        The basis, ``n_components <= n``.
    """

    def __init__(self, basis: NDArray[Any]) -> None:
        if basis.shape[1] > basis.shape[0]:
            raise ValueError(
                f"Cannot project out {basis.shape[1]} components from {basis.shape[0]} values"
            )
        self.basis = basis
        self._factor: Any = None
        self._pinv: NDArray[Any] | None = None
        # the Gram matrix in the basis's type (twice as fast in float32). Its accuracy is lost to near-collinear
        # columns, not to columns of different scales (Cholesky does not mind those): so the conditioning that
        # counts is that of the equilibrated matrix, whose Cholesky factor is the factor's rows over the columns'
        # norms. If that would cost more than about 1e-4 relative accuracy (or float32 cannot factor it at all),
        # the basis is taken in double precision
        gram = (basis.T @ basis).astype(np.float64)
        factor = self._cholesky(gram)
        if basis.dtype != np.float64:
            precise = factor is None
            if factor is not None:
                diagonal = np.abs(np.diag(factor[0])) / np.sqrt(np.diag(gram))
                condition = (diagonal.max() / diagonal.min()) ** 2
                precise = condition * np.finfo(basis.dtype).eps > 1e-4
            if precise:
                # and the projections too: their products in float32 would lose the same accuracy
                self.basis = basis.astype(np.float64)
                gram = self.basis.T @ self.basis
                factor = self._cholesky(gram)
        if factor is not None:
            self._factor = factor
        else:
            self._pinv = np.linalg.pinv(gram)

    @staticmethod
    def _cholesky(gram: NDArray[Any]) -> Any:
        try:
            return scipy.linalg.cho_factor(gram)
        except np.linalg.LinAlgError:
            return None

    def __call__(self, x: NDArray[Any]) -> NDArray[Any]:
        r"""Project a vector ``(n,)`` or the columns of a matrix ``(n, m)``.

        The products with the basis are in the basis's type (a ``float32``
        basis is not converted, a large copy every call); the small solve is
        in double precision.
        """
        dtype = self.basis.dtype
        coefficients = (self.basis.T @ x.astype(dtype, copy=False)).astype(np.float64)
        if self._factor is not None:
            coefficients = scipy.linalg.cho_solve(self._factor, coefficients)
        else:
            assert self._pinv is not None
            coefficients = self._pinv @ coefficients
        return x - self.basis @ coefficients.astype(dtype)
