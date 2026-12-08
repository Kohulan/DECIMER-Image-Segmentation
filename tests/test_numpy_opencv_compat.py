"""The mask expansion works with NumPy 1 and 2, and with OpenCV 4 and 5.

OpenCV 4 returns cv2.HoughLinesP() lines as an (N, 1, 4) array, OpenCV 5 as (N, 4).
NumPy 2 no longer has np.VisibleDeprecationWarning (it is in np.exceptions since NumPy 1.25).
"""

import subprocess
import sys
import warnings

import numpy as np
import pytest

from decimer_segmentation import optimized_complete_structure
from tests.golden import REPO_ROOT

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from decimer_segmentation import complete_structure

LINES_OPENCV_4 = np.array([[[10, 10, 90, 10]], [[10, 50, 90, 80]]], dtype=np.int32)
LINES_OPENCV_5 = LINES_OPENCV_4.reshape(-1, 4)


def detect_with(module, monkeypatch, lines):
    """Line mask of `module` for a white 100 x 100 page, with HoughLinesP returning `lines`."""
    monkeypatch.setattr(module.cv2, "HoughLinesP", lambda *args, **kwargs: lines)
    page = np.ones((100, 100), dtype=bool)  # True = white
    no_structures = np.zeros((100, 100), dtype=bool)
    if module is optimized_complete_structure:
        return module._detect_hough_lines(page, (40, 40), no_structures)
    return module.detect_lines(page, (40, 40), no_structures)


@pytest.mark.parametrize(
    "module", [optimized_complete_structure, complete_structure], ids=["optimized", "old"]
)
def test_hough_lines_accept_both_opencv_shapes(module, monkeypatch):
    opencv_4 = detect_with(module, monkeypatch, LINES_OPENCV_4)
    opencv_5 = detect_with(module, monkeypatch, LINES_OPENCV_5)
    nothing = detect_with(module, monkeypatch, None)

    assert np.array_equal(opencv_4, opencv_5)
    assert opencv_4.any()
    assert not nothing.any()


@pytest.mark.skipif(not hasattr(np, "exceptions"), reason="NumPy < 1.25 has no np.exceptions")
def test_import_without_numpy_visible_deprecation_warning():
    """What NumPy 2 looks like to the package: no np.VisibleDeprecationWarning.

    TensorFlow and OpenCV are imported first: TensorFlow <= 2.15 itself needs the attribute (it
    requires NumPy 1), and only this package's code is under test.
    """
    completed = subprocess.run(
        [sys.executable, "-c",
         "import numpy, tensorflow, tensorflow.keras.layers, cv2\n"
         "if hasattr(numpy, 'VisibleDeprecationWarning'): del numpy.VisibleDeprecationWarning\n"
         "import decimer_segmentation"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
