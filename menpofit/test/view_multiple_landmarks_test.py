import matplotlib

matplotlib.use("Agg")

import menpo.io as mio

from menpofit.visualize import view_image_multiple_landmarks


def test_view_image_multiple_landmarks_with_a_list_of_labels_per_group():
    # a list of lists used to be validated and then never used (UnboundLocalError)
    image = mio.import_builtin_asset("takeo.ppm")
    group = image.landmarks.group_labels[0]
    image.landmarks["second"] = image.landmarks[group]
    view_image_multiple_landmarks(
        image, [group, "second"], with_labels=[["all"], ["all"]]
    )
