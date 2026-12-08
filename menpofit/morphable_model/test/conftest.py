"""The 3DMM tests need menpo3d (``menpofit[3d]``): without it they are not collected."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("menpo3d") else ["*_test.py"]
