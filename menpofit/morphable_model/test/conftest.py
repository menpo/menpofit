"""The 3DMM tests need menpo3d (``menpofit[3d]``), and the fitter's OpenCV: without them they are not collected."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("menpo3d") else ["*_test.py"]
if importlib.util.find_spec("cv2") is None:
    collect_ignore_glob.append("fitter_test.py")
