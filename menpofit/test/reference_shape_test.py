"""The reference shape is the Procrustes mean of the shapes, in their mean orientation."""

import menpo.io as mio
import numpy as np
import pytest
from menpo.shape import PointCloud, mean_pointcloud
from menpo.transform import AlignmentSimilarity, Rotation, Translation, UniformScale

from menpofit.builder import compute_reference_shape


def _shapes():
    # two different faces, each at some poses
    image = mio.import_builtin_asset("takeo.ppm")
    a = image.landmarks["PTS"]
    rng = np.random.RandomState(0)
    b = PointCloud(a.points + rng.randn(*a.points.shape) * 3)
    return a, b


def _posed(shape, degrees, scale, offset):
    centred = Translation(-shape.centre()).apply(shape)
    turned = Rotation.init_from_2d_ccw_angle(degrees).apply(centred)
    return Translation(np.array(offset, float)).apply(
        UniformScale(scale, 2).apply(turned)
    )


def _distance_up_to_a_similarity(x, y):
    return np.abs(AlignmentSimilarity(x, y).apply(x).points - y.points).max()


def test_every_shape_counts_the_same_whatever_its_size():
    # the plain mean weighs each shape by its size in its image: a face four times as big dominates it
    a, b = _shapes()
    same_size = [_posed(a, 5, 1.0, (0, 0)), _posed(b, -5, 1.0, (40, 10))]
    b_bigger = [_posed(a, 5, 1.0, (0, 0)), _posed(b, -5, 4.0, (40, 10))]
    reference = compute_reference_shape(same_size, 150)
    assert (
        _distance_up_to_a_similarity(compute_reference_shape(b_bigger, 150), reference)
        < 1e-6
    )
    plain = mean_pointcloud(b_bigger)
    assert _distance_up_to_a_similarity(plain, reference) > 0.5


def test_it_does_not_depend_on_the_order_of_the_shapes():
    # Procrustes aligns the shapes to the first one; the reference shape is turned to their mean orientation
    a, b = _shapes()
    shapes = [
        _posed(a, 25, 1.0, (0, 0)),
        _posed(b, -10, 1.2, (5, 5)),
        _posed(a, 0, 0.9, (9, 1)),
    ]
    first = compute_reference_shape(shapes, 150)
    for k in (1, 2):
        np.testing.assert_allclose(
            compute_reference_shape(shapes[k:] + shapes[:k], 150).points,
            first.points,
            atol=1e-6,
        )


def test_it_turns_with_the_shapes():
    # (at the shapes' own size: the diagonal of an axis-aligned box changes as a shape turns)
    a, b = _shapes()
    shapes = [_posed(a, 3, 1.0, (0, 0)), _posed(b, -3, 1.1, (5, 5))]
    turned = [_posed(s, 20, 1.0, (0, 0)) for s in shapes]
    expected = Rotation.init_from_2d_ccw_angle(20).apply(
        compute_reference_shape(shapes, None)
    )
    np.testing.assert_allclose(
        compute_reference_shape(turned, None).points, expected.points, atol=1e-6
    )


def _rotation_and_scale(source, target):
    linear = AlignmentSimilarity(source, target).h_matrix[:2, :2]
    return np.degrees(np.arctan2(linear[1, 0], linear[0, 0])), np.sqrt(
        abs(np.linalg.det(linear))
    )


def test_aligned_shapes_are_in_their_mean_orientation_and_size_whatever_their_order():
    from menpofit.builder import align_shapes

    a, b = _shapes()
    shapes = [
        _posed(a, 25, 1.0, (0, 0)),
        _posed(b, -10, 1.2, (5, 5)),
        _posed(a, 3, 0.9, (9, 1)),
    ]
    first = align_shapes(shapes)
    for k in (1, 2):
        again = align_shapes(shapes[k:] + shapes[:k])
        for x, y in zip(again, first[k:] + first[:k]):
            np.testing.assert_allclose(x.points, y.points, atol=1e-6)
    # rescaled shapes align the same, up to their scale: the shapes of an image at every scale agree
    halved = align_shapes([UniformScale(0.5, 2).apply(s) for s in shapes])
    for x, y in zip(halved, first):
        np.testing.assert_allclose(x.points, 0.5 * y.points, atol=1e-6)
    sizes = [np.linalg.norm(Translation(-s.centre()).apply(s).points) for s in shapes]
    assert np.linalg.norm(mean_pointcloud(first).points) == pytest.approx(
        np.mean(sizes)
    )


def test_the_shape_models_means_are_the_template_frames():
    # the compositional algorithms move the template's vertices by the shape model's Jacobian at its mean
    from menpofit.aam import HolisticAAM

    image = mio.import_builtin_asset("takeo.ppm").as_greyscale()
    rng = np.random.RandomState(0)
    training = []
    for angle in (12, -6, 0, 3, 6, 9):
        im = image.rotate_ccw_about_centre(angle).rescale(0.5)
        im.landmarks["PTS"].points[:] += rng.randn(68, 2) * 0.5
        training.append(im)
    aam = HolisticAAM(
        training, group="PTS", diagonal=60, scales=(0.5, 1.0), verbose=False
    )
    for shape_model, appearance_model in zip(aam.shape_models, aam.appearance_models):
        frame = appearance_model.mean().landmarks["source"]
        rotation, scale = _rotation_and_scale(frame, shape_model.model.mean())
        assert abs(rotation) < 0.05
        assert scale == pytest.approx(1, abs=0.02)


def test_an_incremented_shape_model_has_the_mean_of_one_trained_at_once():
    from menpofit.modelinstance import OrthoPDM

    a, b = _shapes()
    rng = np.random.RandomState(1)
    shapes = [
        _posed(
            a if i % 2 else b,
            rng.uniform(-15, 15),
            rng.uniform(0.8, 1.2),
            rng.uniform(-9, 9, 2),
        )
        for i in range(20)
    ]
    shapes = [PointCloud(s.points + rng.randn(68, 2)) for s in shapes]
    batch = OrthoPDM(shapes)
    incremented = OrthoPDM(shapes[:10])
    incremented.increment(shapes[10:])
    rotation, scale = _rotation_and_scale(incremented.model.mean(), batch.model.mean())
    assert abs(rotation) < 0.05
    assert scale == pytest.approx(1, abs=1e-3)
