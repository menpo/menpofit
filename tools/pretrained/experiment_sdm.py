"""Tune the pretrained SDM: train variants on LFPW and fit the test faces from the boxes of OpenCV's detector.

    python tools/pretrained/experiment_sdm.py /path/to/300w NAME [options]

What the authors' experiments (the CVPR 2016 recipe) do and the first pretrained SDM did not: they train around
the boxes of the detector that is used at test time (a small noise on them), and on rotated and mirrored copies of
the images.
"""

import argparse
import inspect
import time
from functools import partial
from pathlib import Path

import numpy as np

import menpo.io as mio
from menpo.feature import hellinger_vector_128_dsift
from menpo.landmark import face_ibug_68_to_face_ibug_68
from menpo.shape import PointCloud, bounding_box
from menpodetect import load_opencv_frontal_face_detector
from menpofit.fitter import noisy_shape_from_bounding_box
from menpofit.io import PickleWrappedFitter, image_greyscale_crop_preprocess
from menpofit.sdm import RegularizedSDM
from common import image_paths, load, overlap  # noqa: E402

DETECTOR = load_opencv_frontal_face_detector()


def best_detection(image, truth_box):
    boxes = DETECTOR(image)
    best = max(boxes, key=lambda box: overlap(box, truth_box), default=None)
    return best if best is not None and overlap(best, truth_box) > 0 else None


def mirror_landmarks(points):
    """The 68 points of a mirrored face, in the order of the markup again (left and right swapped)."""
    # the labeller function without its decorator, which gives the indices of the labels
    _, m = inspect.unwrap(face_ibug_68_to_face_ibug_68)(points)
    order = np.hstack(
        [
            m["jaw"][::-1],
            m["right_eyebrow"][::-1],
            m["left_eyebrow"][::-1],
            m["nose"][:4],
            m["nose"][4:][::-1],
            np.roll(m["right_eye"][::-1], 4),
            np.roll(m["left_eye"][::-1], 4),
            np.roll(m["mouth"][:12][::-1], 7),
            np.roll(m["mouth"][12:][::-1], 5),
        ]
    )
    return PointCloud(points.points[order])


def square(centre, edge):
    return bounding_box(centre - edge / 2.0, centre + edge / 2.0)


def with_box(image, use_boxes):
    box = (
        best_detection(image, image.landmarks["PTS"].bounding_box())
        if use_boxes
        else None
    )
    image.landmarks["detector_box"] = (
        box if box is not None else image.landmarks["PTS"].bounding_box()
    )
    return image, box is not None


def augmented(image, n_rotations, rng):
    """The image, its mirror and `n_rotations` random rotations of +-30 degrees, with the detector box (kept
    axis aligned) following the face."""
    box = image.landmarks["detector_box"]
    edge = np.array(box.range())
    out = [image]
    mirrored = image.mirror()
    mirrored.landmarks["PTS"] = mirror_landmarks(mirrored.landmarks["PTS"])
    mirrored.landmarks["detector_box"] = square(
        mirrored.landmarks["detector_box"].centre(), edge
    )
    out.append(mirrored)
    for angle in rng.randint(-30, 30, size=n_rotations):
        rotated = image.rotate_ccw_about_centre(float(angle))
        rotated.landmarks["detector_box"] = square(
            rotated.landmarks["detector_box"].centre(), edge
        )
        out.append(rotated)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument("--alpha", type=float, default=200.0)
    parser.add_argument("--n-perturbations", type=int, default=20)
    parser.add_argument(
        "--noise",
        type=float,
        nargs=3,
        default=None,
        help="scale, rotation, translation noise",
    )
    parser.add_argument(
        "--boxes", action="store_true", help="train around the boxes of the detector"
    )
    parser.add_argument(
        "--rotations",
        type=int,
        default=None,
        help="augment: mirror and this many rotations",
    )
    parser.add_argument("--train", default="lfpw", choices=["lfpw", "all"])
    args = parser.parse_args()
    start = time.time()
    rng = np.random.RandomState(0)

    folders = (
        ["lfpw/trainset"]
        if args.train == "lfpw"
        else ["afw", "helen/trainset", "ibug", "lfpw/trainset"]
    )
    images, n_detected = [], 0
    for path in image_paths(args.root, folders):
        image, found = with_box(load(path), args.boxes)
        n_detected += found
        images.extend(
            augmented(image, args.rotations, rng)
            if args.rotations is not None
            else [image]
        )
    print(
        f"{args.name}: {len(images)} training images, {n_detected} with a detection",
        flush=True,
    )

    perturb = (
        partial(noisy_shape_from_bounding_box, noise_percentage=list(args.noise))
        if args.noise is not None
        else noisy_shape_from_bounding_box
    )
    fitter = RegularizedSDM(
        images,
        group="PTS",
        bounding_box_group_glob="detector_box" if args.boxes else None,
        alpha=args.alpha,
        patch_features=partial(hellinger_vector_128_dsift, dtype=np.float32),
        patch_shape=[(32, 32), (24, 24), (24, 24), (16, 16)],
        diagonal=200,
        scales=(0.5, 0.5, 1.0, 1.0),
        n_iterations=4,
        n_perturbations=args.n_perturbations,
        perturb_from_gt_bounding_box=perturb,
    )
    trained = time.time()
    del images
    wrapper = PickleWrappedFitter(
        None, (fitter,), {}, {}, {}, image_preprocess=image_greyscale_crop_preprocess
    )

    for folder, limit in (("lfpw/testset", None), ("helen/testset", 150)):
        errors, missed = [], 0
        for path in image_paths(args.root, [folder])[:limit]:
            image = mio.import_image(path)
            truth = image.landmarks["PTS"]
            box = best_detection(
                image.as_greyscale() if image.n_channels == 3 else image,
                truth.bounding_box(),
            )
            if box is None:
                missed += 1
                continue
            errors.append(wrapper.fit_from_bb(image, box, gt_shape=truth).final_error())
        errors = np.array(errors)
        print(
            f"{args.name} {folder}: {len(errors)} fitted, {missed} missed; median {np.median(errors):.4f} "
            f"mean {errors.mean():.4f} <0.05 {100 * np.mean(errors < 0.05):.0f}% <0.1 {100 * np.mean(errors < 0.1):.0f}%",
            flush=True,
        )
    print(
        f"{args.name}: trained in {(trained - start) / 60:.0f} min, total {(time.time() - start) / 60:.0f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
