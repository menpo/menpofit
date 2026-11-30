"""Build the pretrained fitter `frontal_face_sdm` (menpofit.sdm.load_frontal_face_fitter).

    python tools/pretrained/build_frontal_face_sdm.py /path/to/300w OUTPUT_DIR [--no-evaluate]

/path/to/300w is the folder of the 300-W download (images/{afw,helen,ibug,lfpw}/...). It trains the
`RegularizedSDM` of the documentation (RootSIFT patches, four stages) on the 3,283 images of the training sets
of LFPW and HELEN, IBUG and AFW (not part of this repository: their licence is for non-commercial research,
which also applies to the fitter). The starting shapes are a small noise around the boxes OpenCV's frontal face
detector finds on each image (the ground truth box where it finds none), and every image is also trained mirrored
and with one random rotation of up to 30 degrees. It writes OUTPUT_DIR/<filename of the fitter> and prints its size and SHA-256, which `menpofit.io`
checks, then fits the test sets of LFPW and HELEN from the boxes of that detector.

It keeps all the images and the samples of a level in memory: about 3283 * 3 * 5 samples of 8,704 float32 each.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np

import menpo.io as mio
from menpo.base import LazyList
from menpo.feature import hellinger_vector_128_dsift
from menpofit.fitter import noisy_shape_from_bounding_box
from menpofit.io import (
    PickleWrappedFitter,
    filename_for_fitter,
    image_greyscale_crop_preprocess,
)
from menpofit.sdm import RegularizedSDM
from common import TRAINING, describe_file, evaluate, image_paths, load  # noqa: E402
from experiment_sdm import augmented, with_box  # noqa: E402


def variant(paths, boxes, index):
    """Image `index // 3` as it is, mirrored, or rotated by a fixed random angle."""
    image = load(paths[index // 3])
    image.landmarks["detector_box"] = boxes[index // 3]
    rng = np.random.RandomState(index // 3)
    return augmented(image, 1, rng)[index % 3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-evaluate", action="store_true")
    parser.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="train on the first N images only, to try the script",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.root, TRAINING)[: args.n_train]
    print(f"{len(paths)} training images", flush=True)
    # the detector boxes once, then every image with its mirror and two rotations is made when it is needed: the
    # 13,000 of them do not fit in memory
    boxes = []
    for path in paths:
        image, _ = with_box(load(path), True)
        boxes.append(image.landmarks["detector_box"])
    images = LazyList.init_from_index_callable(
        partial(variant, paths, boxes), 3 * len(paths)
    )
    print(f"{len(images)} images with their mirrors and rotations", flush=True)

    fitter = RegularizedSDM(
        images,
        group="PTS",
        bounding_box_group_glob="detector_box",
        alpha=2000.0,
        patch_features=partial(hellinger_vector_128_dsift, dtype=np.float32),
        patch_shape=[(32, 32), (24, 24), (24, 24), (16, 16)],
        diagonal=200,
        scales=(0.5, 0.5, 1.0, 1.0),
        n_iterations=4,
        n_perturbations=5,
        perturb_from_gt_bounding_box=partial(
            noisy_shape_from_bounding_box, noise_percentage=[0.03, 0, 0.05]
        ),
        verbose=True,
    )
    print(fitter, flush=True)

    wrapper = partial(
        PickleWrappedFitter,
        None,
        (fitter,),
        {},
        {},
        {},
        image_preprocess=image_greyscale_crop_preprocess,
    )
    path = args.out / filename_for_fitter("frontal_face_sdm")
    # protocol 4: the default one writes the arrays as text, which makes the file half as big again
    mio.export_pickle(wrapper, path, overwrite=True, protocol=4)
    describe_file(path)
    if not args.no_evaluate:
        evaluate(args.root, path)


if __name__ == "__main__":
    sys.exit(main())
