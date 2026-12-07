r"""Points on a model's surface, and the model's shape and texture at them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse
from menpo3d.rasterize import rasterize_barycentric_coordinates

if TYPE_CHECKING:
    from collections.abc import Sequence

    from menpo.model import PCAModel, PCAVectorModel
    from menpo.shape import TriMesh
    from numpy.typing import NDArray


@dataclass(frozen=True)
class SurfaceSamples:
    r"""Points on a mesh's surface, each in barycentric coordinates of a triangle.

    Parameters
    ----------
    vertex_indices : ``(n_samples, 3)`` `ndarray`
        The vertices of each point's triangle.
    bcoords : ``(n_samples, 3)`` `ndarray`
        The barycentric coordinates of each point in its triangle.
    """

    vertex_indices: NDArray[Any]
    bcoords: NDArray[Any]

    @classmethod
    def at_vertices(cls, vertices: NDArray[Any]) -> SurfaceSamples:
        r"""Samples exactly at the given vertices (such as a model's landmarks)."""
        vertices = np.asarray(vertices)
        bcoords = np.zeros((len(vertices), 3))
        bcoords[:, 0] = 1
        return cls(np.repeat(vertices[:, None], 3, axis=1), bcoords)

    @property
    def n_samples(self) -> int:
        return len(self.bcoords)

    def interpolate(self, per_vertex: NDArray[Any]) -> NDArray[Any]:
        r"""A per-vertex quantity at the samples.

        Parameters
        ----------
        per_vertex : ``(n_vertices, ...)`` `ndarray`

        Returns
        -------
        sampled : ``(n_samples, ...)`` `ndarray`
        """
        return np.einsum(
            "nv...,nv->n...", per_vertex[self.vertex_indices], self.bcoords
        )


def visible_samples(
    mesh_in_image: TriMesh,
    image_shape: Sequence[int],
    n_samples: int | None,
    rng: np.random.Generator,
) -> SurfaceSamples:
    r"""Points on the visible surface of a mesh, at pixel centres of an image.

    Parameters
    ----------
    mesh_in_image : `menpo.shape.TriMesh`
        The mesh projected into the image: (row, column, depth) per vertex.
    image_shape : ``(height, width)``
        The image's shape.
    n_samples : `int` or ``None``
        How many of the visible pixels to sample, drawn without replacement;
        ``None`` (or more than are visible) samples them all.
    rng : `numpy.random.Generator`
        The random numbers for the draw.

    Returns
    -------
    samples : :class:`SurfaceSamples`
    """
    _, bcoords, tri_indices = rasterize_barycentric_coordinates(
        mesh_in_image, image_shape
    )
    if n_samples is not None and n_samples < len(tri_indices):
        chosen = np.sort(rng.choice(len(tri_indices), n_samples, replace=False))
        bcoords, tri_indices = bcoords[chosen], tri_indices[chosen]
    return SurfaceSamples(mesh_in_image.trilist[tri_indices], bcoords)


def shape_basis_at(shape_model: PCAModel[Any], samples: SurfaceSamples) -> NDArray[Any]:
    r"""The shape model's basis at the samples, per unit of each normalised weight.

    The basis is scaled by the square roots of the eigenvalues, so the
    parameters are the model's normalised weights, whose prior is a unit
    Gaussian.

    Parameters
    ----------
    shape_model : `menpo.model.PCAModel`
        A model of 3D meshes.
    samples : :class:`SurfaceSamples`

    Returns
    -------
    basis : ``(n_samples, 3, n_components)`` `ndarray`
    """
    n_components = shape_model.n_components
    components = shape_model.components.reshape(n_components, -1, 3)
    basis = np.einsum(
        "pnvd,nv->ndp", components[:, samples.vertex_indices], samples.bcoords
    )
    return basis * np.sqrt(shape_model.eigenvalues)


class TextureSampler:
    r"""A texture model laid out for sampling at points on the surface.

    The basis is kept vertex by vertex (each vertex's channels and components
    together, scaled by the square roots of the eigenvalues, in the model's
    type), so the texture at a set of samples is a sparse interpolation
    matrix (three vertices a sample) times it: contiguous rows rather than a
    scattered gather from the model's component-by-component layout. It holds
    a copy of the basis.

    Parameters
    ----------
    texture_model : `menpo.model.PCAVectorModel`
        A model of per-vertex textures of ``n_channels`` channels.
    n_channels : `int`
        The number of channels of the texture.
    """

    def __init__(self, texture_model: PCAVectorModel[Any], n_channels: int) -> None:
        n_components = texture_model.n_components
        components = texture_model.components
        scale = np.sqrt(texture_model.eigenvalues).astype(components.dtype)
        self.n_channels = n_channels
        self.n_components = n_components
        #: ``(n_vertices, n_channels)``: the mean
        self.mean = texture_model.mean_vector.reshape(-1, n_channels)
        #: ``(n_vertices, n_channels * n_components)``: the basis, vertex by vertex
        self.basis = np.ascontiguousarray(
            (components * scale[:, None])
            .reshape(n_components, -1, n_channels)
            .transpose(1, 2, 0)
            .reshape(-1, n_channels * n_components)
        )

    def at(self, samples: SurfaceSamples) -> tuple[NDArray[Any], NDArray[Any]]:
        r"""The mean and basis at the samples, as :func:`texture_at` gives them."""
        n = samples.n_samples
        interpolation = scipy.sparse.csr_matrix(
            (
                samples.bcoords.ravel().astype(self.basis.dtype),
                samples.vertex_indices.ravel(),
                np.arange(0, 3 * n + 1, 3),
            ),
            shape=(n, len(self.basis)),
        )
        mean = samples.interpolate(self.mean).T
        basis = (
            (interpolation @ self.basis)
            .reshape(n, self.n_channels, self.n_components)
            .transpose(1, 0, 2)
            .reshape(-1, self.n_components)
        )
        return mean, basis


def texture_at(
    texture_model: PCAVectorModel[Any], samples: SurfaceSamples, n_channels: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""The texture model's mean and basis at the samples, channel by channel.

    A texture vector holds the channels of each vertex in turn. The sampled
    textures are ordered channel by channel instead, each channel's samples in
    turn, as an image sampled at the points is. To sample one model many
    times, make a :class:`TextureSampler` once.

    Parameters
    ----------
    texture_model : `menpo.model.PCAVectorModel`
        A model of per-vertex textures of ``n_channels`` channels.
    samples : :class:`SurfaceSamples`
    n_channels : `int`
        The number of channels of the texture.

    Returns
    -------
    mean : ``(n_channels, n_samples)`` `ndarray`
        The mean texture.
    basis : ``(n_channels * n_samples, n_components)`` `ndarray`
        The basis, per unit of each normalised weight (scaled by the square
        roots of the eigenvalues), in the model's type.
    """
    return TextureSampler(texture_model, n_channels).at(samples)
