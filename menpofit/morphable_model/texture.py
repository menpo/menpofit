r"""Building an "in-the-wild" texture model from images and fitted meshes.

As itwmm builds them (Booth et al., "3D Reconstruction of 'In-the-Wild' Faces
in Images and Videos", TPAMI 2018): image features are sampled at the vertices
of meshes fitted to in-the-wild images, the self-occluded vertices are left
out, robust PCA with missing values (:func:`menpofit.math.robust_pca_missing`)
fills them in and discards the outliers (hair, glasses, hands...), and a PCA
of the completed samples is the texture model. A texture of image features
rather than colours makes the fit's texture term robust to the lighting.
"""

from __future__ import annotations

from collections.abc import Iterable, Sized
from typing import TYPE_CHECKING, Any

import numpy as np
from menpo.model import PCAVectorModel
from menpo.shape import TriMesh
from menpo3d.rasterize import rasterize_barycentric_coordinates

from menpofit.math.robust_pca import robust_pca_missing

if TYPE_CHECKING:
    from menpo.image import Image
    from numpy.typing import NDArray


def vertex_visibility(
    mesh_in_image: TriMesh, render_diagonal: float = 600.0, tolerance: float = 5e-3
) -> NDArray[Any]:
    r"""Which vertices of a mesh in an image are not hidden by the mesh itself.

    The mesh is rasterised with the smallest depth nearest (as menpo3d's
    rasterisers keep it), scaled so its projection's bounding-box diagonal is
    ``render_diagonal`` pixels and its depth range is that of its projection;
    a vertex is visible if its depth is within ``tolerance`` (a fraction of the
    diagonal) of the depth rendered at its pixel.

    Parameters
    ----------
    mesh_in_image : `menpo.shape.TriMesh`
        The mesh projected into the image: (row, column, depth) per vertex,
        smaller depths nearer.
    render_diagonal : `float`, optional
        The diagonal, in pixels, of the rendering the test is made on.
    tolerance : `float`, optional
        How far behind the rendered surface a vertex may be and still count as
        visible, as a fraction of ``render_diagonal``.

    Returns
    -------
    visible : ``(n_vertices,)`` `ndarray` of `bool`
    """
    points = mesh_in_image.points.astype(float)
    lo, hi = points.min(axis=0), points.max(axis=0)
    xy_diagonal = np.linalg.norm(hi[:2] - lo[:2])
    if xy_diagonal == 0:
        raise ValueError("The mesh's projection is a point")
    scale = render_diagonal / xy_diagonal
    depth_scale = (
        scale * np.mean(hi[:2] - lo[:2]) / (hi[2] - lo[2] if hi[2] > lo[2] else 1.0)
    )
    scaled = np.empty_like(points)
    scaled[:, :2] = (points[:, :2] - lo[:2]) * scale + 2  # a 2 pixel border
    scaled[:, 2] = (points[:, 2] - lo[2]) * depth_scale
    shape = tuple(int(v) for v in np.ceil(scaled[:, :2].max(axis=0)) + 3)
    trilist = mesh_in_image.trilist
    yx, _, tri_indices = rasterize_barycentric_coordinates(
        TriMesh(scaled, trilist=trilist), shape
    )
    front = np.full(shape, -1)
    front[yx[:, 0], yx[:, 1]] = tri_indices
    pixel = np.round(scaled[:, :2]).astype(int)
    tri = front[pixel[:, 0], pixel[:, 1]]
    # the depth of the triangle in front at the vertex's own position (its plane), not at the pixel centre: on a
    # steep slope the two differ by more than any useful tolerance
    has = tri >= 0
    a, b, c = (scaled[trilist[tri[has], i]] for i in range(3))
    q = scaled[has, :2]
    ab, ac, aq = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], q - a[:, :2]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (aq[:, 0] * ac[:, 1] - aq[:, 1] * ac[:, 0]) / det
        w = (ab[:, 0] * aq[:, 1] - ab[:, 1] * aq[:, 0]) / det
    surface = a[:, 2] + v * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2])
    visible = np.ones(len(points), dtype=bool)
    # a degenerate triangle in front (det 0) hides nothing
    visible[has] = ~(scaled[has, 2] > surface + tolerance * render_diagonal)
    return visible


def sample_vertex_features(
    feature_image: Image, mesh_in_image: TriMesh
) -> NDArray[Any]:
    r"""The image's features at each vertex's projection.

    Parameters
    ----------
    feature_image : `menpo.image.Image`
        The image (of features).
    mesh_in_image : `menpo.shape.TriMesh`
        The mesh in the image's coordinates: (row, column, ...) per vertex.

    Returns
    -------
    features : ``(n_vertices, n_channels)`` `ndarray`
    """
    return feature_image.sample(mesh_in_image.points[:, :2]).T


def build_texture_model(
    features_and_meshes: Iterable[tuple[Image, TriMesh]],
    n_components: float = 0.99,
    lambda_: float | None = None,
    tol: float = 1e-6,
    max_iters: int = 1000,
    dtype: Any = np.float32,
) -> tuple[PCAVectorModel[Any], NDArray[Any]]:
    r"""A texture model from feature images and meshes fitted to them.

    Parameters
    ----------
    features_and_meshes : iterable of (`menpo.image.Image`, `menpo.shape.TriMesh`)
        Each feature image with its fitted mesh in its coordinates (row,
        column, depth, smaller depths nearer), all meshes in one topology and
        the faces at about the same size in every image. An iterable that
        makes them one at a time (such as a `menpo.base.LazyList`) keeps only
        one in memory.
    n_components : `int` or `float`, optional
        The components kept: a number, or the fraction of the variance (as
        menpo's ``trim_components``); 0.99 as itwmm.
    lambda_ : `float` or ``None``, optional
        The weight of the robust PCA's sparse term; ``None`` is
        :func:`~menpofit.math.robust_pca_missing`'s default (principal
        component pursuit's). Smaller weights treat more of the data as
        outliers; itwmm used 0.01, for 100 images of dense SIFT at 53,215
        vertices (with far fewer features, that leaves no variance).
    tol, max_iters : optional
        The robust PCA's stopping tolerance and most iterations.
    dtype : optional
        The data's type: ``float32`` halves the memory, which is about eleven
        times ``n_samples * n_vertices * n_channels`` values for the robust PCA.

    Returns
    -------
    model : `menpo.model.PCAVectorModel`
        The texture model: a texture vector holds the channels of each vertex
        in turn, as :map:`MorphableModelFitter` expects.
    visible : ``(n_samples, n_vertices)`` `ndarray` of `bool`
        Which vertices each sample saw.
    """
    # with a known number of samples, each goes straight into the data matrix (stacking a list would hold it twice)
    n_samples = (
        len(features_and_meshes) if isinstance(features_and_meshes, Sized) else None
    )
    X: NDArray[Any] | None = None
    rows: list[NDArray[Any]] = []
    visibility = []
    n_channels = 0
    for i, (feature_image, mesh) in enumerate(features_and_meshes):
        features = sample_vertex_features(feature_image, mesh)
        n_channels = features.shape[1]
        row = features.astype(dtype).ravel()
        if n_samples is not None:
            if X is None:
                X = np.empty((n_samples, row.size), dtype=dtype)
            X[i] = row
        else:
            rows.append(row)
        visibility.append(vertex_visibility(mesh))
    if not visibility:
        raise ValueError("No images to build a texture model from")
    if X is None:
        X = np.stack(rows)
        del rows
    visible = np.stack(visibility)
    # each vertex's channels are observed together
    observed = np.repeat(visible, n_channels, axis=1)
    A, E = robust_pca_missing(
        X, observed, lambda_=lambda_, tol=tol, max_iters=max_iters
    )
    del X, E, observed
    if np.allclose(A, A[0]):
        raise ValueError(
            "The robust PCA left the same texture for every sample (no variance): "
            "its sparse term's weight, lambda_, is too small for this data"
        )
    model = PCAVectorModel(A, inplace=True).trim_components(n_components)
    return model, visible
