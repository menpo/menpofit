"""Fit the test sets of LFPW and HELEN with a built pretrained fitter (what the build scripts end with).

python tools/pretrained/evaluate.py /path/to/300w FITTER.pkl
"""

import sys

from common import evaluate

if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2])
