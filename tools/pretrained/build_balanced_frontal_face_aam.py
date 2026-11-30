"""Build the pretrained fitter `balanced_frontal_face_aam` (menpofit.aam.load_balanced_frontal_face_fitter).

    python tools/pretrained/build_balanced_frontal_face_aam.py /path/to/300w OUTPUT_DIR [--no-evaluate]

/path/to/300w is the folder of the 300-W download (images/{afw,helen,ibug,lfpw}/...). The model is trained on
the 3,283 images of the training sets of LFPW and HELEN, IBUG and AFW (not part of this repository: their
licence is for non-commercial research, which also applies to the model), as described in the docstring of the
loader. It writes OUTPUT_DIR/<filename of the fitter> and prints its size and SHA-256, which `menpofit.io` checks.
Then it fits the test sets of LFPW and HELEN from the boxes of OpenCV's frontal face detector.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np

import menpo.io as mio
from menpo.base import LazyList
from menpo.feature import fast_dsift
from menpofit.aam import LucasKanadeAAMFitter, PatchAAM, WibergInverseCompositional
from menpofit.builder import compute_reference_shape
from menpofit.io import (
    PickleWrappedFitter,
    filename_for_fitter,
    image_greyscale_crop_preprocess,
)
from common import TRAINING, describe_file, evaluate, image_paths, landmarks, load  # noqa: E402

DIAGONAL = 110
PATCH_SHAPE = (13, 13)
SAMPLING_STEP = 4
N_SHAPE = [5, 20]
N_APPEARANCE = [30, 150]
MAX_ITERS = [25, 5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-evaluate", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.root, TRAINING)
    print(f"{len(paths)} training images", flush=True)
    # the mean of the shapes of all the images, from their landmark files only
    reference_shape = compute_reference_shape(
        [mio.import_landmark_file(p.with_suffix(".pts"))["PTS"] for p in paths],
        DIAGONAL,
    )
    images = LazyList.init_from_iterable(paths, f=load)

    aam = PatchAAM(
        images,
        group="PTS",
        reference_shape=reference_shape,
        holistic_features=fast_dsift,
        diagonal=DIAGONAL,
        scales=(0.5, 1.0),
        patch_shape=[PATCH_SHAPE, PATCH_SHAPE],
        max_shape_components=N_SHAPE,
        max_appearance_components=N_APPEARANCE,
        batch_size=100,
        verbose=True,
    )

    sampling_grid = np.zeros(PATCH_SHAPE, dtype=bool)
    sampling_grid[::SAMPLING_STEP, ::SAMPLING_STEP] = True
    fitter_kwargs = dict(
        lk_algorithm_cls=WibergInverseCompositional,
        sampling=[sampling_grid, sampling_grid],
        n_shape=N_SHAPE,
        n_appearance=N_APPEARANCE,
    )
    fit_kwargs = dict(max_iters=MAX_ITERS)
    wrapper = partial(
        PickleWrappedFitter,
        LucasKanadeAAMFitter,
        (aam,),
        fitter_kwargs,
        fit_kwargs,
        fit_kwargs,
        image_preprocess=image_greyscale_crop_preprocess,
    )
    path = args.out / filename_for_fitter("balanced_frontal_face_aam")
    # protocol 4: the default one writes the arrays as text, which makes the file half as big again
    mio.export_pickle(wrapper, path, overwrite=True, protocol=4)
    describe_file(path)
    if not args.no_evaluate:
        evaluate(args.root, path)


if __name__ == "__main__":
    sys.exit(main())
