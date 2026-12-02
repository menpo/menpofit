from __future__ import annotations

from typing import TYPE_CHECKING

from menpofit.io import load_fitter

if TYPE_CHECKING:
    from menpofit.io import PickleWrappedFitter


def load_frontal_face_fitter() -> PickleWrappedFitter:
    r"""
    Loads a frontal face fitter that returns 68 facial landmark points (the
    standard iBUG68 markup) from the bounding box of a face detector.

    It is the :map:`RegularizedSDM` of the documentation: four stages of
    cascaded regression on the RootSIFT descriptor of the patch around every
    landmark (`menpo.feature.hellinger_vector_128_dsift`), on the images
    rescaled to a face of diagonal 200 pixels. It is **tied to the frontal face
    detector of OpenCV** (``menpodetect.load_opencv_frontal_face_detector()``):
    it was trained from starting shapes that are a small noise around the boxes
    of that detector (and on mirrored and rotated copies of the images), so
    give it the boxes of that detector, or of another that has boxes of the
    same kind.

        =================== =======================================
        Parameter           Value
        =================== =======================================
        `diagonal`          200
        `scales`            (0.5, 0.5, 1.0, 1.0)
        `n_iterations`      4
        `patch_shape`       [(32, 32), (24, 24), (24, 24), (16, 16)]
        `patch_features`    `menpo.feature.hellinger_vector_128_dsift`
        `alpha`             2000
        `n_perturbations`   5
        =================== =======================================

    It is trained on the LFPW trainset, HELEN trainset, IBUG and AFW datasets
    (3283 images in total), which are hosted in
    http://ibug.doc.ic.ac.uk/resources/facial-point-annotations/. **Their
    licence is for non-commercial research, which also applies to this
    fitter: do not use it for anything commercial.**

    Note that the first time you invoke this function, menpofit will download
    the fitter from the menpofit releases on GitHub, check it and store it
    in ``~/.cache/menpofit`` for future use.

    Returns
    -------
    fitter : :map:`SupervisedDescentFitter`
        A pre-trained fitter that has ``fit_from_bb``.
    """
    return load_fitter("frontal_face_sdm")
