.. _api-lk-index:

:mod:`menpofit.lk`
==================

Lucas-Kanade Alignment
----------------------
LK performs alignment (or optical flow estimation) between a template image
and a test image with respect to an affine transformation.

.. toctree::
    :maxdepth: 1

    LucasKanadeFitter

Optimisation Algorithms
-----------------------

.. toctree::
    :maxdepth: 1

    ForwardAdditive
    ForwardCompositional
    InverseCompositional

Linearisations
--------------
What an algorithm linearises (the template, or the warped image), which the
residuals use instead of knowing the algorithm.

.. toctree::
    :maxdepth: 1

    Linearisation
    LinearisedTemplate
    LinearisedWarpedImage
    LinearisedImage

Residuals
---------

.. toctree::
    :maxdepth: 1

    SSD
    FourierSSD
    ECC
    GradientImages
    GradientCorrelation

Fitting Result
--------------

.. toctree::
    :maxdepth: 1

    LucasKanadeResult
    LucasKanadeAlgorithmResult
