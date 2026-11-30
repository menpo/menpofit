"""What the scripts that build the pretrained fitters share: the 300-W training images, and the evaluation."""

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

import menpo.io as mio
from menpofit.error import euclidean_distance_indexed_normalised_error

TRAINING = ("afw", "helen/trainset", "ibug", "lfpw/trainset")
TESTING = ("lfpw/testset", "helen/testset")
IMAGES = {".png", ".jpg", ".jpeg"}


def image_paths(root, folders):
    return sorted(
        p
        for folder in folders
        for p in (Path(root) / "images" / folder).iterdir()
        if p.suffix.lower() in IMAGES and p.with_suffix(".pts").exists()
    )


def load(path):
    # the images are large: nothing needs more than a diagonal of 400 pixels
    image = mio.import_image(path).crop_to_landmarks_proportion(0.3, group="PTS")
    if image.diagonal() > 400:
        image = image.rescale(400.0 / image.diagonal())
    return image.as_greyscale() if image.n_channels == 3 else image


def landmarks(paths):
    return [mio.import_landmark_file(p.with_suffix(".pts"))["PTS"] for p in paths]


def describe_file(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    print(
        f"{Path(path).name}: {Path(path).stat().st_size / 1e6:.0f} MB, sha256 {digest}",
        flush=True,
    )


def overlap(a, b):
    """The intersection over union of two bounding boxes."""
    (a_low, a_high), (b_low, b_high) = a.bounds(), b.bounds()
    inside = np.clip(
        np.minimum(a_high, b_high) - np.maximum(a_low, b_low), 0, None
    ).prod()
    union = (a_high - a_low).prod() + (b_high - b_low).prod() - inside
    return inside / union


# the outer eye corners of the iBUG 68 markup: the inter-ocular distance of the 300-W challenge
inter_ocular_error = partial(
    euclidean_distance_indexed_normalised_error, index1=36, index2=45
)


def evaluate(root, path):
    """Fit the test sets of LFPW and HELEN from the boxes of OpenCV's frontal face detector, with the
    fitter as a user gets it (loaded from its pickle). Of the detections of an image, the one with the
    largest overlap with the box of the ground truth is used (the face that was annotated); an image
    with no detection that overlaps it counts as not detected."""
    from menpodetect import load_opencv_frontal_face_detector

    detect = load_opencv_frontal_face_detector()
    fitter = mio.import_pickle(path)()
    for folder in TESTING:
        errors, nme, missed = [], [], 0
        for p in image_paths(root, [folder]):
            image = mio.import_image(p)
            truth = image.landmarks["PTS"]
            boxes = detect(image.as_greyscale() if image.n_channels == 3 else image)
            best = max(
                boxes, key=lambda box: overlap(box, truth.bounding_box()), default=None
            )
            if best is None or overlap(best, truth.bounding_box()) == 0:
                missed += 1
                continue
            result = fitter.fit_from_bb(image, best, gt_shape=truth)
            errors.append(result.final_error())
            nme.append(result.final_error(compute_error=inter_ocular_error))
        errors, nme = np.array(errors), np.array(nme)
        print(
            f"{folder}: {len(errors)} faces fitted, {missed} not detected; error (normalised by the face size) "
            f"mean {errors.mean():.4f}, median {np.median(errors):.4f}, "
            f"{100 * np.mean(errors < 0.05):.0f}% below 0.05, {100 * np.mean(errors < 0.1):.0f}% below 0.1",
            flush=True,
        )
        print(
            f"{folder}: inter-ocular NME (outer eye corners) mean {100 * nme.mean():.2f}%, "
            f"median {100 * np.median(nme):.2f}%, {100 * np.mean(nme > 0.08):.1f}% failures above 0.08",
            flush=True,
        )
