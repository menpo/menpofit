r"""The dense 3D error of a reconstructed face, as the 3dMDLab and 4DMaja benchmarks measure it.

From the evaluation of itwmm (Booth et al., "3D Reconstruction of 'In-the-Wild'
Faces in Images and Videos", TPAMI 2018): the ground truth's vertices near the
nose are kept (the inner face), the reconstruction, in the same topology, is
aligned to them by a similarity transform, and each kept ground-truth vertex's
distance to the nearest point on the aligned reconstruction's surface is
divided by a distance between the eyes. With the landmarks itwmm's evaluation
uses (:data:`NOSE_LANDMARK`, :data:`EYE_CORNER_LANDMARKS`), the errors of the
reconstructions shipped with the 3dMDLab benchmark are those it publishes, to
within 1%.

itwmm's published areas under the curve and failure rates (error range 0 to
0.105, step 0.01) were computed with menpofit before its 0.9 fix of the bins
(they ran to 0.11; the failures are the errors above 0.11): computed with
:func:`menpofit.error.area_under_curve_and_failure_rate` now, the same errors
give a lower area and a higher failure rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import numpy as np
from menpo.shape import PointCloud
from menpo.transform import AlignmentSimilarity

if TYPE_CHECKING:
    from menpo.shape import TriMesh
    from numpy.typing import NDArray

# itwmm's evaluation takes its 49 landmarks as the iBUG 68 from the 20th on (``[19:]``), not as the 68 without the
# jaw and the inner mouth corners, and then labels them as the iBUG 49. Its "nose tip" and "outer eye corners" are
# therefore these of the 68; they are kept so that the errors are those the benchmarks publish.

#: the landmark (of the iBUG 68) the inner face is centred on, as itwmm's evaluation takes it: 33, below the nose
NOSE_LANDMARK: Final[int] = 33
#: the landmarks (of the iBUG 68) whose distance normalises the error, as itwmm's evaluation takes them: 38 and 47,
#: on the upper and lower eyelids of the two eyes (its "outer eye corners")
EYE_CORNER_LANDMARKS: Final[tuple[int, int]] = (38, 47)


def inner_face_mask(
    gt_mesh: TriMesh, landmark_vertices: NDArray[Any], radius: float
) -> NDArray[Any]:
    r"""The ground truth's vertices within a radius of the nose landmark.

    Parameters
    ----------
    gt_mesh : `menpo.shape.TriMesh`
        The ground-truth mesh.
    landmark_vertices : ``(68,)`` `ndarray` of `int`
        The vertices of the iBUG 68 landmarks in the mesh's topology.
    radius : `float`
        The radius, in the mesh's units (1 for the 3dMDLab and 4DMaja meshes,
        as itwmm's evaluation).

    Returns
    -------
    mask : ``(n_points,)`` `ndarray` of `bool`
    """
    nose = gt_mesh.points[landmark_vertices[NOSE_LANDMARK]]
    return np.linalg.norm(gt_mesh.points - nose, axis=1) < radius


def dense_vertex_error(
    fit: TriMesh,
    gt_mesh: TriMesh,
    landmark_vertices: NDArray[Any],
    radius: float = 1.0,
) -> NDArray[Any]:
    r"""The normalised distance from each inner-face vertex of the ground truth to the fit.

    Both meshes must share their topology (vertex ``i`` of one corresponds to
    vertex ``i`` of the other). The inner face (:func:`inner_face_mask`) is
    cut from both, the fit is aligned to the ground truth by a similarity
    transform over the corresponding vertices, and each ground-truth vertex's
    distance to the nearest point on the aligned fit's surface is divided by
    the ground truth's outer-eye-corner distance.

    Parameters
    ----------
    fit : `menpo.shape.TriMesh`
        The reconstruction, in any units, position and orientation.
    gt_mesh : `menpo.shape.TriMesh`
        The ground truth.
    landmark_vertices : ``(68,)`` `ndarray` of `int`
        The vertices of the iBUG 68 landmarks in the shared topology.
    radius : `float`, optional
        The inner face's radius about the nose landmark, in the ground truth's
        units.

    Returns
    -------
    errors : ``(n_inner_vertices,)`` `ndarray`
        The error of each ground-truth vertex of the inner face.
    """
    if fit.n_points != gt_mesh.n_points:
        raise ValueError(
            f"The fit has {fit.n_points} points and the ground truth {gt_mesh.n_points}: "
            "they must share their topology"
        )
    landmark_vertices = np.asarray(landmark_vertices)
    mask = inner_face_mask(gt_mesh, landmark_vertices, radius)
    fit_inner = fit.from_mask(mask)
    gt_inner = gt_mesh.from_mask(mask)
    aligned = AlignmentSimilarity(
        PointCloud(fit_inner.points), PointCloud(gt_inner.points)
    ).apply(fit_inner)
    nearest, _ = aligned.snap_pointcloud_to_surface(PointCloud(gt_inner.points))
    distance = np.linalg.norm(nearest.points - gt_inner.points, axis=1)
    a, b = (gt_mesh.points[landmark_vertices[i]] for i in EYE_CORNER_LANDMARKS)
    return distance / np.linalg.norm(a - b)
