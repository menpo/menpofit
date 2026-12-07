.. _api-morphable_model-index:

:mod:`menpofit.morphable_model`
===============================

Fitting 3D Morphable Models to images. Needs menpo3d: install
``menpofit[3d]``.

Algorithms
----------
Gauss-Newton algorithms that fit the model's shape and the camera to an image,
from itwmm (Booth et al., TPAMI 2018).

.. toctree::
    :maxdepth: 1

    ProjectOutForwardAdditive
    SimultaneousForwardAdditive
    MorphableModelLucasKanade
    MorphableModelAlgorithmResult

Camera derivatives
------------------
The derivatives of a camera's projection with respect to the shape parameters
and to an update of the camera, and the update they assume.

.. toctree::
    :maxdepth: 1

    derivatives

Fitting terms
-------------
The terms of a fit (the texture against the image, and the landmarks), the
model's shape and texture at points on its surface, and the Gauss-Newton
system they are added to.

.. toctree::
    :maxdepth: 1

    terms
    sampling
    system
