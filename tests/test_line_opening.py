"""The counted line opening gives the same mask as OpenCV's morphological opening.

The line masks of the mask expansion are openings with long line kernels. On OpenCV 4 these are slow, so there the
package counts window sums instead (_open_line). These tests call _open_line directly, so they run on every OpenCV
version, whatever the version switch picks.
"""

import cv2
import numpy as np
import pytest

from decimer_segmentation import optimized_complete_structure as ocs


def _reference(image, length, horizontal):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1) if horizontal else (1, length))
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=2)


def _assert_same(image, length, horizontal):
    got = ocs._open_line(image, length, horizontal)
    want = _reference(image, length, horizontal)
    assert got.dtype == np.uint8
    assert got.shape == image.shape
    assert np.array_equal(got, want), (image.shape, length, horizontal)
    return want


def test_open_line_matches_opencv_on_random_images():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        h, w = (int(v) for v in rng.integers(1, 65, 2))
        image = ((rng.random((h, w)) < rng.uniform(0.3, 0.97)) * 255).astype(np.uint8)
        length = int(rng.integers(1, 2 * max(h, w) + 4))
        for horizontal in (True, False):
            _assert_same(image, length, horizontal)


@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("length", [2, 3, 4, 5, 8, 9])
def test_open_line_matches_opencv_on_interior_runs(length, horizontal):
    """One run of m - 1, m and m + 1 pixels inside the image, m = 2 * length - 1 (two openings make one of m)."""
    m = 2 * length - 1
    for run in (m - 1, m, m + 1):
        image = np.zeros((40, 200), np.uint8)
        image[20, 50:50 + run] = 255
        if not horizontal:
            image = np.ascontiguousarray(image.T)
        want = _assert_same(image, length, horizontal)
        assert want.any() == (run >= m)


@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 7, 8, 60, 100])
def test_open_line_edge_cases(length, horizontal):
    """All set, nothing set, one pixel, runs touching each border, and kernels longer than the image side."""
    borders = np.zeros((30, 50), np.uint8)
    borders[0, :] = 255  # top row
    borders[29, :10] = 255  # bottom row, touching the left border
    borders[10, : length + 1] = 255  # touching the left border
    borders[15, 50 - length - 1 :] = 255  # touching the right border
    borders[5:20, 0] = 255  # left column
    borders[:7, 49] = 255  # right column, touching the top border
    for image in (
        np.full((30, 50), 255, np.uint8),
        np.zeros((30, 50), np.uint8),
        np.full((1, 1), 255, np.uint8),
        borders,
        np.ascontiguousarray(borders.T),
    ):
        _assert_same(image, length, horizontal)


def test_open_line_of_one_pixel_returns_the_input():
    image = np.zeros((20, 30), np.uint8)
    image[3, 4:9] = 255
    image[10, 20] = 255
    for horizontal in (True, False):
        assert np.array_equal(ocs._open_line(image, 1, horizontal), image)


def test_open_line_work_arrays_stay_the_image_size():
    """A kernel much longer than the image must not grow the work arrays (counted allocations, not RSS).

    Counts of the image's own size take a few bytes per pixel; arrays padded by the kernel length take
    about 5 bytes per pixel times (width + m - 1) / width, here over 30 per image pixel.
    """
    import tracemalloc

    image = np.zeros((200, 1000), np.uint8)
    image[50, :] = 255
    tracemalloc.start()
    try:
        ocs._open_line(image, 3000, True)  # m = 5999, six times the image width
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * image.size, peak


def test_open_line_runs_row_filters_only(monkeypatch):
    """A column filter keeps OpenCV buffers of the kernel's height at the image width (memory grows with the kernel,
    unseen by tracemalloc); the vertical pass runs as a row filter on the transposed image instead."""
    kernel_sizes = []
    box_filter = cv2.boxFilter

    def spy(src, ddepth, ksize, *args, **kwargs):
        kernel_sizes.append(tuple(ksize))
        return box_filter(src, ddepth, ksize, *args, **kwargs)

    monkeypatch.setattr(cv2, "boxFilter", spy)
    image = np.zeros((40, 60), np.uint8)
    for horizontal in (True, False):
        ocs._open_line(image, 7, horizontal)
    assert kernel_sizes
    assert all(height == 1 for _, height in kernel_sizes), kernel_sizes


def test_lines_are_counted_on_opencv_4_only():
    """OpenCV 4 opens with long line kernels slowly, so only there the package counts. OpenCV 5 opens on its own."""
    assert ocs._COUNT_LINES == cv2.__version__.startswith("4.")


def test_line_detection_uses_the_switch(monkeypatch):
    """With the switch on, the line masks come from _open_line (2 calls); off, from OpenCV (0 calls). Same mask."""
    rng = np.random.default_rng(1)
    page = np.ones((300, 400), dtype=bool)  # True = white, as the eroded page
    page[::40, :] = False  # table rows
    page[:, ::50] = False  # table columns
    page &= rng.random(page.shape) > 0.02  # specks
    calls = []
    counted = ocs._open_line

    def spy(*args):
        calls.append(args)
        return counted(*args)

    monkeypatch.setattr(ocs, "_open_line", spy)
    masks = {}
    for switch in (True, False):
        calls.clear()
        monkeypatch.setattr(ocs, "_COUNT_LINES", switch)
        masks[switch] = ocs._detect_horizontal_vertical_lines(page, (60, 80))
        assert len(calls) == (2 if switch else 0)
    assert masks[True].any()
    assert np.array_equal(masks[True], masks[False])
