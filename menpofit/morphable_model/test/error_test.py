from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from menpo.shape import TriMesh
from menpo.transform import Rotation, Similarity
from numpy.testing import assert_allclose

from menpofit.morphable_model.error import (
    EYE_CORNER_LANDMARKS,
    NOSE_LANDMARK,
    dense_vertex_error,
    inner_face_mask,
)


def face_like(n: int = 30) -> tuple[TriMesh, Any]:
    # a curved patch with 68 landmark vertices spread over it; the nose landmark in the middle
    grid = TriMesh.init_2d_grid((n, n))
    xy = (grid.points - (n - 1) / 2) / (n - 1) * 2  # [-1, 1]
    z = 0.3 * np.exp(-(xy**2).sum(axis=1) * 2)
    mesh = TriMesh(np.column_stack([xy, z]), trilist=grid.trilist)
    landmarks = np.random.RandomState(0).choice(mesh.n_points, 68, replace=False)
    landmarks[NOSE_LANDMARK] = (n // 2) * n + n // 2
    landmarks[EYE_CORNER_LANDMARKS[0]] = (n // 3) * n + n // 4
    landmarks[EYE_CORNER_LANDMARKS[1]] = (n // 3) * n + 3 * n // 4
    return mesh, landmarks


def test_a_perfect_fit_has_no_error() -> None:
    mesh, landmarks = face_like()
    errors = dense_vertex_error(mesh, mesh, landmarks, radius=0.8)
    assert errors.shape == (inner_face_mask(mesh, landmarks, 0.8).sum(),)
    assert_allclose(errors, 0, atol=1e-12)


def test_the_error_ignores_a_similarity_transform_of_the_fit() -> None:
    mesh, landmarks = face_like()
    R = Rotation.init_from_3d_ccw_angle_around_y(30).h_matrix[:3, :3]
    transform = Similarity(
        np.block([[2.5e4 * R, np.array([[3.0], [-1.0], [7.0]])], [np.zeros((1, 3)), 1]])
    )
    errors = dense_vertex_error(transform.apply(mesh), mesh, landmarks, radius=0.8)
    assert_allclose(errors, 0, atol=1e-9)


def test_the_error_is_to_the_surface_not_to_the_corresponding_vertex() -> None:
    # vertices slid along a flat surface: every vertex is elsewhere, the surface is the same
    grid = TriMesh.init_2d_grid((20, 20))
    flat = TriMesh(
        np.column_stack([grid.points, np.zeros(grid.n_points)]), trilist=grid.trilist
    )
    landmarks = np.arange(68) * 5
    landmarks[NOSE_LANDMARK] = 10 * 20 + 10
    slid = flat.points.copy()
    inner = (slid[:, 0] > 1) & (slid[:, 0] < 18) & (slid[:, 1] > 1) & (slid[:, 1] < 18)
    slid[inner, 1] += 0.3
    errors = dense_vertex_error(
        TriMesh(slid, trilist=flat.trilist), flat, landmarks, radius=5.0
    )
    assert_allclose(errors, 0, atol=1e-9)
    assert np.abs(slid - flat.points).max() == pytest.approx(0.3)


def test_the_error_is_relative_to_the_eye_corner_distance() -> None:
    mesh, landmarks = face_like()
    bumped = mesh.points.copy()
    bumped[:, 2] += 0.05 * np.cos(mesh.points[:, 0] * 3)
    fit = TriMesh(bumped, trilist=mesh.trilist)
    errors = dense_vertex_error(fit, mesh, landmarks, radius=0.8)
    assert errors.mean() > 1e-3
    # all in other units: the same normalised errors
    scaled = dense_vertex_error(
        TriMesh(bumped * 1000, trilist=mesh.trilist),
        TriMesh(mesh.points * 1000, trilist=mesh.trilist),
        landmarks,
        radius=800,
    )
    assert_allclose(scaled, errors, rtol=1e-6)


def test_the_inner_face_is_within_the_radius_of_the_nose() -> None:
    mesh, landmarks = face_like()
    mask = inner_face_mask(mesh, landmarks, 0.5)
    d = np.linalg.norm(mesh.points - mesh.points[landmarks[NOSE_LANDMARK]], axis=1)
    assert np.array_equal(mask, d < 0.5)
    assert 0 < mask.sum() < mesh.n_points


def test_the_fit_must_share_the_topology() -> None:
    mesh, landmarks = face_like()
    with pytest.raises(ValueError):
        dense_vertex_error(face_like(20)[0], mesh, landmarks)


def test_the_landmarks_are_those_itwmms_evaluation_takes() -> None:
    # itwmm: ibug49 = face_ibug_49_to_face_ibug_49(points_68[19:]); nose tip = its nose[-5]; eye corners = ibug49
    # points [36 - 17, 45 - 17]. Labelling the 68 that way gives the landmarks used here.
    from menpo.landmark import face_ibug_49_to_face_ibug_49

    _, mapping = face_ibug_49_to_face_ibug_49(np.zeros((49, 2)), return_mapping=True)
    first = 19  # the 68 from the 20th on
    assert first + int(mapping["nose"][-5]) == NOSE_LANDMARK
    assert (first + 36 - 17, first + 45 - 17) == EYE_CORNER_LANDMARKS
