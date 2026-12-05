from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from menpo.transform import PiecewiseAffine
from menpofit.differentiable import DL, DX

if TYPE_CHECKING:
    from numpy.typing import NDArray


class DifferentiablePiecewiseAffine(PiecewiseAffine, DL, DX):
    r"""
    A differentiable Piecewise Affine Transformation.

    This is composed of a number of triangles defined be a set of `source` and
    `target` vertices. These vertices are related by a common triangle `list`.
    No limitations on the nature of the triangle `list` are imposed. Points can
    then be mapped via barycentric coordinates from the `source` to the `target`
    space. Trying to map points that are not contained by any source triangle
    throws a `TriangleContainmentError`, which contains diagnostic information.

    The transform can compute its own derivative with respect to spatial changes,
    as well as anchor landmark changes.
    """

    def d_dl(self, points: NDArray[Any]) -> NDArray[Any]:
        r"""
        The derivative of the warp with respect to spatial changes in anchor
        landmark points or centres, evaluated at points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dl : ``(n_points, n_centres, n_dims)`` `ndarray`
            The Jacobian wrt landmark changes.

            ``d_dl[i, k, m]`` is the scalar differential change that the
            any dimension of the ``i``'th point experiences due to a first order
            change in the ``m``'th dimension of the ``k``'th landmark point.

            Note that at present this assumes that the change in every
            dimension is equal.
        """
        tri_index, alpha_i, beta_i = self.index_alpha_beta(points)
        # for the jacobian we only need
        # gamma = 1 - alpha - beta
        # for each vertex (i, j, & k)
        # gamma is the 'far edge' weighting wrt the vertex in question.
        # given gamma implicitly for the first vertex in our trilist,
        # we can permute around to get the others. (e.g. rotate CW around
        # the triangle to get the j'th vertex-as-prime variant,
        # and once again to the kth).
        #
        # alpha_j = 1 - alpha_i - beta_i
        # gamma_j = alpha_i
        # gamma_k = beta_i
        #
        # TODO this ordering is empirically correct but I don't know why..
        #
        # we stack all the gamma's together
        # so gamma_ijk.shape = (n_sample_points, 3)
        gamma_ijk = np.hstack(
            ((1 - alpha_i - beta_i)[:, None], alpha_i[:, None], beta_i[:, None])
        )
        # the jacobian wrt source is of shape
        # (n_sample_points, n_source_points, 2)
        jac = np.zeros((points.shape[0], self.n_points, 2))
        # per sample point, find the source points for the ijk vertices of
        # the containing triangle - only these points will get a non 0
        # jacobian value
        ijk_per_point = self.trilist[tri_index]
        # to index into the jacobian, we just need a linear iterator for the
        # first axis - literally [0, 1, ... , n_sample_points]. The
        # reshape is needed to make it broadcastable with the other indexing
        # term, ijk_per_point.
        linear_iterator = np.arange(points.shape[0]).reshape((-1, 1))
        # in one line, we are done.
        jac[linear_iterator, ijk_per_point] = gamma_ijk[..., None]
        return jac

    def d_dx(self, points: NDArray[Any]) -> NDArray[Any]:
        r"""
        The first order derivative of the warp with respect to spatial changes
        evaluated at points.

        Parameters
        ----------
        points : ``(n_points, n_dims)`` `ndarray`
            The spatial points at which the derivative should be evaluated.

        Returns
        -------
        d_dx : ``(n_points, n_dims, n_dims)`` `ndarray`
            The Jacobian wrt spatial changes.

            ``d_dx[i, j, k]`` is the scalar differential change that the
            ``j``'th dimension of the ``i``'th point experiences due to a first
            order change in the ``k``'th dimension.

            Inside a triangle this is the linear part of the triangle's affine
            map. The warp is not differentiable on the edges between
            triangles: a point on an edge takes the triangle it is assigned to,
            and a point at a source vertex takes the mean of the linear parts
            of the triangles that share the vertex (Matthews and Baker's
            convention for composing piecewise affine warps).

        Raises
        ------
        TriangleContainmentError:
            If any point is outside any triangle of this PWA.
        """
        linear, vertex_mean = self._linear_parts()
        if points.shape == self.source.points.shape and np.array_equal(
            points, self.source.points
        ):
            # the source's vertices (what composition asks for): no need to find them in the triangles, which
            # would also replace the cache of where the points the warp is applied to are
            return vertex_mean
        tri_index, alpha, beta = self.index_alpha_beta(points)
        d_dx = linear[tri_index]
        # the points at a vertex of their triangle (a barycentric coordinate of 1, up to rounding)
        weights = np.stack([1 - alpha - beta, alpha, beta], axis=1)
        corner = np.argmax(weights, axis=1)
        at_vertex = weights[np.arange(len(corner)), corner] > 1 - 1e-9
        vertex = self.trilist[tri_index[at_vertex], corner[at_vertex]]
        d_dx[at_vertex] = vertex_mean[vertex]
        return d_dx

    def _linear_parts(self) -> tuple[NDArray[Any], NDArray[Any]]:
        # the linear part of each triangle's affine map from source to target, T S^-1 with S and T the
        # matrices of the triangle's edge vectors from its first vertex, (n_tris, 2, 2); and its mean over the
        # triangles that share each vertex, (n_points, 2, 2). Triangles with no area map nothing and are left
        # out of the means.
        S_inv, vertex_mean_of = self._source_parts()
        tgt = self.target.points[self.trilist]
        T = np.stack([tgt[:, 1] - tgt[:, 0], tgt[:, 2] - tgt[:, 0]], axis=2)
        linear = T @ S_inv
        vertex_mean = (vertex_mean_of @ linear.reshape(len(linear), 4)).reshape(
            -1, 2, 2
        )
        return linear, vertex_mean

    def _source_parts(self) -> tuple[NDArray[Any], Any]:
        # what depends only on the (immutable) source, computed once: each triangle's S^-1 (zero for a triangle
        # with no area) and the sparse (n_points, n_tris) matrix that averages over the triangles at each vertex
        cached = getattr(self, "_source_parts_cache", None)
        if cached is None:
            from scipy.sparse import csr_matrix

            src = self.source.points[self.trilist]
            S = np.stack([src[:, 1] - src[:, 0], src[:, 2] - src[:, 0]], axis=2)
            det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
            has_area = np.abs(det) > 1e-12 * np.abs(S).max(axis=(1, 2)) ** 2
            S_inv = np.zeros_like(S)
            S_inv[has_area] = np.linalg.inv(S[has_area])
            triangles = np.flatnonzero(has_area)
            vertices = self.trilist[triangles].ravel()
            incidence = csr_matrix(
                (np.ones(len(vertices)), (vertices, np.repeat(triangles, 3))),
                shape=(self.n_points, len(self.trilist)),
            )
            count = np.asarray(incidence.sum(axis=1)).ravel()
            cached = (
                S_inv,
                csr_matrix(incidence.multiply(1 / np.maximum(count, 1)[:, None])),
            )
            self._source_parts_cache = cached
        return cached
