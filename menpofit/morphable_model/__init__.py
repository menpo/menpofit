r"""Fitting 3D Morphable Models to images.

This subpackage needs menpo3d, for its cameras, rasterisers and model classes:
install it with ``pip install menpofit[3d]``.
"""

try:
    from .algorithm.lk import (
        MorphableModelLucasKanade,
        ProjectOutForwardAdditive,
        SimultaneousForwardAdditive,
    )
    from .fitter import MorphableModelFitter
    from .result import MorphableModelFitterResult, MorphableModelResult
except ModuleNotFoundError as e:  # pragma: no cover - depends on the environment
    # without the 3d extra nothing is imported here; any other missing module is an error
    if (e.name or "").split(".")[0] not in ("menpo3d", "cv2"):
        raise
