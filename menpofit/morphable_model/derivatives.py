r"""The derivatives of a camera's projection, and the camera update they assume.

The Jacobians follow menpofit's convention (see :map:`DP`): ``(n_points,
n_parameters, 2)``, the last axis in the image's order (row, column), as the
cameras' ``apply`` returns them and as menpo's image gradients are ordered.

The camera parameters are updated (:func:`update_camera`) as

- the focal length, if it is optimised, additively;
- the rotation by composing a small rotation after it: the update
  :math:`(\delta q_x, \delta q_y, \delta q_z)` is the vector part of the
  quaternion :math:`(1, \delta q_x, \delta q_y, \delta q_z)`, normalised, so to
  first order the rotated points move by :math:`2\,\delta q \times R x`;
- the translation additively. An orthographic camera's projection does not
  depend on the depth translation, so it is not a parameter of its update.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.transform import Rotation, Translation
from menpo3d.camera import OrthographicCamera, PerspectiveCamera

if TYPE_CHECKING:
    from numpy.typing import NDArray


def n_camera_parameters(
    camera: OrthographicCamera, with_focal_length: bool = False
) -> int:
    r"""The number of parameters in an update of the camera.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    with_focal_length : `bool`, optional
        Whether the focal length is a parameter.

    Returns
    -------
    n_parameters : `int`
        3 for the rotation, then 3 translations for a perspective camera or 2
        for an orthographic one, and 1 more with the focal length.
    """
    n_translations = 3 if isinstance(camera, PerspectiveCamera) else 2
    return int(with_focal_length) + 3 + n_translations


def _d_projection_d_view(
    camera: OrthographicCamera, points_in_view: NDArray[Any]
) -> NDArray[Any]:
    # the derivative of the projected (row, column) with respect to the point in the camera's view (x, y, z):
    # (n_points, 2, 3)
    f = camera.projection_transform.focal_length
    n_points = len(points_in_view)
    d = np.zeros((n_points, 2, 3))
    if isinstance(camera, PerspectiveCamera):
        x, y, z = points_in_view.T
        d[:, 0, 1] = f / z
        d[:, 0, 2] = -f * y / z**2
        d[:, 1, 0] = f / z
        d[:, 1, 2] = -f * x / z**2
    elif isinstance(camera, OrthographicCamera):
        d[:, 0, 1] = f
        d[:, 1, 0] = f
    else:
        raise TypeError(f"Expected a perspective or orthographic camera, not {camera}")
    return d


def d_projection_d_shape_parameters(
    camera: OrthographicCamera,
    points_in_view: NDArray[Any],
    shape_basis: NDArray[Any],
) -> NDArray[Any]:
    r"""The derivative of the projected points with respect to the shape parameters.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    points_in_view : ``(n_points, 3)`` `ndarray`
        The shape instance's points with the camera's view transform (its
        rotation and translation) applied.
    shape_basis : ``(n_points, 3, n_parameters)`` `ndarray`
        The change of each point per unit of each shape parameter, in the
        model's frame (before the view transform).

    Returns
    -------
    d_dp : ``(n_points, n_parameters, 2)`` `ndarray`
        The derivative of the projected (row, column) of each point.
    """
    R = camera.rotation_transform.h_matrix[:3, :3]
    basis_in_view = np.einsum("ij,njp->nip", R, shape_basis)
    d_view = _d_projection_d_view(camera, points_in_view)
    return np.einsum("nki,nip->npk", d_view, basis_in_view)


def d_projection_d_camera_parameters(
    camera: OrthographicCamera,
    points_in_view: NDArray[Any],
    with_focal_length: bool = False,
) -> NDArray[Any]:
    r"""The derivative of the projected points with respect to an update of the camera.

    The parameters are those :func:`update_camera` takes, in its order: the
    focal length (if ``with_focal_length``), the rotation (3), then the
    translation (3 for a perspective camera, 2 for an orthographic one).

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera.
    points_in_view : ``(n_points, 3)`` `ndarray`
        The points with the camera's view transform (its rotation and
        translation) applied.
    with_focal_length : `bool`, optional
        Whether the focal length is a parameter.

    Returns
    -------
    d_dp : ``(n_points, n_parameters, 2)`` `ndarray`
        The derivative of the projected (row, column) of each point.
    """
    n_points = len(points_in_view)
    n_translations = n_camera_parameters(camera) - 3
    # the derivative of the point in the view with respect to each parameter except the focal length: (n_points, 3, n)
    d_view = np.zeros((n_points, 3, 3 + n_translations))
    rotated = points_in_view - camera.translation_transform.translation_component
    for axis in range(3):
        # a small rotation about an axis moves R x by 2 e_axis x R x
        d_view[:, :, axis] = 2 * np.cross(np.eye(3)[axis], rotated)
    for axis in range(n_translations):
        d_view[:, axis, 3 + axis] = 1
    d = np.einsum("nki,nip->npk", _d_projection_d_view(camera, points_in_view), d_view)
    if not with_focal_length:
        return d
    # the projection, less its principal point, is the focal length times (y, x) (over z for a perspective camera)
    d_f = points_in_view[:, [1, 0]]
    if isinstance(camera, PerspectiveCamera):
        d_f = d_f / points_in_view[:, 2:]
    return np.concatenate([d_f[:, None], d], axis=1)


def update_camera(
    camera: OrthographicCamera, delta: NDArray[Any], with_focal_length: bool = False
) -> OrthographicCamera:
    r"""The camera after an update, as :func:`d_projection_d_camera_parameters` assumes.

    Parameters
    ----------
    camera : `menpo3d.camera.OrthographicCamera`
        A perspective or orthographic camera. It is not changed.
    delta : ``(n_parameters,)`` `ndarray`
        The update: the focal length (if ``with_focal_length``), the rotation
        (3), then the translation (3 for a perspective camera, 2 for an
        orthographic one).
    with_focal_length : `bool`, optional
        Whether the update has a focal length.

    Returns
    -------
    camera : `menpo3d.camera.OrthographicCamera`
        The updated camera, of the same type.
    """
    delta = np.asarray(delta, dtype=float)
    expected = n_camera_parameters(camera, with_focal_length)
    if delta.shape != (expected,):
        raise ValueError(
            f"Expected an update of {expected} parameters, not {delta.shape}"
        )
    camera = camera.copy()
    if with_focal_length:
        camera.projection_transform.focal_length += delta[0]
        delta = delta[1:]
    q = np.concatenate([[1.0], delta[:3]])
    small = Rotation.init_3d_from_quaternion(q / np.linalg.norm(q))
    camera.rotation_transform = Rotation(
        small.h_matrix[:3, :3] @ camera.rotation_transform.h_matrix[:3, :3]
    )
    t = camera.translation_transform.translation_component.copy()
    t[: len(delta) - 3] += delta[3:]
    camera.translation_transform = Translation(t)
    return camera
