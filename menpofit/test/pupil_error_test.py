import numpy as np
import pytest
from menpo.landmark import face_ibug_49_to_face_ibug_49, face_ibug_68_to_face_ibug_68
from menpo.shape import PointCloud

from menpofit.error import mean_pupil_49_error, mean_pupil_68_error


@pytest.mark.parametrize(
    "n_points, labeller, error",
    [
        (68, face_ibug_68_to_face_ibug_68, mean_pupil_68_error),
        (49, face_ibug_49_to_face_ibug_49, mean_pupil_49_error),
    ],
)
def test_mean_pupil_error_is_the_mean_error_over_the_pupil_distance(
    n_points, labeller, error
):
    # these used to raise a TypeError: the labellers take return_mapping, not include_mapping
    rng = np.random.RandomState(0)
    shape = PointCloud(rng.rand(n_points, 2) * 100)
    gt_shape = PointCloud(rng.rand(n_points, 2) * 100)
    _, mapping = labeller(gt_shape.points, return_mapping=True)
    pupil_distance = np.linalg.norm(
        gt_shape.points[mapping["left_eye"]].mean(0)
        - gt_shape.points[mapping["right_eye"]].mean(0)
    )
    mean_error = np.linalg.norm(shape.points - gt_shape.points, axis=1).mean()
    assert error(shape, gt_shape) == pytest.approx(mean_error / pupil_distance)
