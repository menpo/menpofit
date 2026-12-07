from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from menpo.image import Image
from menpo.shape import TriMesh
from numpy.testing import assert_allclose

pytest.importorskip("menpo3d")

from menpofit.morphable_model.texture import (  # noqa: E402
    build_texture_model,
    sample_vertex_features,
    vertex_visibility,
)


def grid(
    n: int,
    offset: tuple[float, float] = (0.0, 0.0),
    depth: Any = 0.0,
    spacing: float = 1.0,
) -> TriMesh:
    g = TriMesh.init_2d_grid((n, n))
    points = g.points * spacing + np.array(offset)
    z = np.broadcast_to(np.asarray(depth, dtype=float), (len(points),))
    return TriMesh(np.column_stack([points, z]), trilist=g.trilist)


def test_a_surface_that_hides_nothing_is_all_visible() -> None:
    assert vertex_visibility(grid(20)).all()
    # a steep slope in depth: comparing at pixel centres instead of the vertices marked much of it hidden
    steep = grid(20, depth=np.repeat(np.arange(20.0), 20) * 5)
    assert vertex_visibility(steep).all()


def test_vertices_behind_a_nearer_surface_are_hidden() -> None:
    back = grid(21, depth=10.0)
    front = grid(5, offset=(8.0, 8.0), depth=0.0, spacing=1.0)
    both = TriMesh(
        np.vstack([back.points, front.points]),
        trilist=np.vstack([back.trilist, front.trilist + back.n_points]),
    )
    visible = vertex_visibility(both)
    behind = np.all((back.points[:, :2] > 8.5) & (back.points[:, :2] < 11.5), axis=1)
    assert behind.sum() > 0
    assert not visible[: back.n_points][behind].any()
    assert visible[: back.n_points][
        ~np.all((back.points[:, :2] >= 8) & (back.points[:, :2] <= 12), axis=1)
    ].all()
    assert visible[back.n_points :].all()


def test_features_are_sampled_at_the_vertices() -> None:
    pixels = np.random.RandomState(0).rand(2, 15, 15)
    mesh = grid(10, offset=(2.0, 3.0))
    features = sample_vertex_features(Image(pixels), mesh)
    r, c = mesh.points[:, 0].astype(int), mesh.points[:, 1].astype(int)
    assert_allclose(features, pixels[:, r, c].T)


def test_the_texture_model_recovers_the_texture_space_despite_occlusion(
    monkeypatch: Any,
) -> None:
    # textures from a rank-2 model. In each image a corner of the face is hidden (as by the face itself, a
    # different corner as the pose changes: every vertex is seen in some images; the visibility is tested above,
    # here it is given) and its pixels hold garbage; in some images something else (garbage) covers part of the
    # face unmasked: the robust PCA must treat it as outliers
    import menpofit.morphable_model.texture as texture_module

    rng = np.random.RandomState(1)
    n, n_channels = 14, 2
    face = grid(n, offset=(2.0, 2.0))
    n_vertices = face.n_points
    corners = [
        np.all(face.points[:, :2] < 6, axis=1),
        np.all(face.points[:, :2] > 11, axis=1),
        (face.points[:, 0] < 6) & (face.points[:, 1] > 11),
    ]
    order = iter([corners[i % 3] for i in range(40)])
    monkeypatch.setattr(texture_module, "vertex_visibility", lambda mesh: ~next(order))
    mean = rng.rand(n_vertices * n_channels)
    basis = np.linalg.qr(rng.randn(n_vertices * n_channels, 2))[0]
    rows, cols = face.points[:, 0].astype(int), face.points[:, 1].astype(int)
    samples = []
    for i in range(40):
        texture = (mean + basis @ (rng.randn(2) * 3)).reshape(n_vertices, n_channels)
        pixels = np.zeros((n_channels, n + 4, n + 4))
        pixels[:, rows, cols] = texture.T
        hidden = corners[i % 3]
        pixels[:, rows[hidden], cols[hidden]] = rng.rand(n_channels, hidden.sum()) * 50
        if i % 4 == 0:
            pixels[:, 8:10, 8:10] = rng.rand(n_channels, 2, 2) * 50
        samples.append((Image(pixels), face))
    # (with these gross outliers, a sparse weight a little above the default recovers the space exactly)
    model, visible = build_texture_model(
        samples, n_components=2, lambda_=0.08, dtype=np.float64
    )
    assert visible.shape == (40, n_vertices)
    assert np.array_equal(visible[0], ~corners[0]) and np.array_equal(
        visible[1], ~corners[1]
    )
    # the model's components span the true basis: the hidden part filled in, the garbage left out
    components = model.components.T
    residual = basis - components @ (components.T @ basis)
    assert np.linalg.norm(residual) < 1e-2, np.linalg.norm(residual)


def test_no_images_is_an_error() -> None:
    with pytest.raises(ValueError):
        build_texture_model([])


def test_a_sparse_weight_that_leaves_no_variance_is_an_error() -> None:
    rng = np.random.RandomState(2)
    mesh = grid(6)
    samples = [(Image(rng.rand(1, 6, 6)), mesh) for _ in range(10)]
    with pytest.raises(ValueError, match="lambda_"):
        build_texture_model(samples, lambda_=1e-6, dtype=np.float64)
