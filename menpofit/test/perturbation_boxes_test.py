"""The bounding boxes generated for training are the ones asked for, however often they are generated."""

from functools import partial

import menpo.io as mio
import numpy as np

from menpofit.fitter import (
    generate_perturbations_from_gt,
    noisy_shape_from_bounding_box,
)


def test_a_second_call_gives_only_its_own_boxes():
    image = mio.import_builtin_asset("takeo.ppm")
    np.random.seed(0)
    perturb = partial(noisy_shape_from_bounding_box, noise_percentage=0.05)
    boxes = generate_perturbations_from_gt([image], 10, perturb, gt_group="PTS")
    assert len(boxes(image)) == 10
    # the boxes of the first call were read back too: 10 instead of 3
    boxes = generate_perturbations_from_gt([image], 3, perturb, gt_group="PTS")
    assert len(boxes(image)) == 3
    assert len(list(image.landmarks.keys_matching("__generated_bb_*"))) == 3
    assert "PTS" in image.landmarks.group_labels
