"""The mask expansion on box-sized masks gives exactly the masks of 1.7.0 (tests/oracle_postprocess.py).

The cases are drawn here, at test time: the new code and the oracle see the same pixels in the same
run, so OpenCV's drawing (which differs between versions) cannot matter.
"""

import cv2
import numpy as np
import pytest

from decimer_segmentation import optimized_complete_structure as ocs
from tests import oracle_postprocess as oracle
from tests.golden import TEST_PAGE_PNG, legacy_case

LEGACY_SIZE = (300, 300)


def box_of(mask):
    """(tight box, crop) of a full-page mask; ((0, 0, 0, 0), empty) when it has no pixel."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return (0, 0, 0, 0), np.zeros((0, 0), bool)
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return (y0, x0, y1, x1), mask[y0:y1, x0:x1]


def page_and(*extra):
    """The legacy page with its 3 masks, plus extra (H, W) masks."""
    image, masks, _ = legacy_case()
    if extra:
        masks = np.concatenate([masks] + [m[:, :, None] for m in extra], axis=2)
    return image.copy(), masks


def zeros():
    return np.zeros((1200, 1600), bool)


def case_legacy():
    return (*page_and(), LEGACY_SIZE)


def case_empty_mask():
    return (*page_and(zeros()), LEGACY_SIZE)


def case_no_seed():
    white = zeros()
    white[1000:1100, 100:200] = True  # nothing is drawn there
    return (*page_and(white), LEGACY_SIZE)


def case_identical_masks():
    image, masks = page_and()
    return image, np.concatenate([masks, masks[:, :, :1]], axis=2), LEGACY_SIZE


def case_duplicate_across_kinds():
    """A mask that expands to a hollow frame, and the frame itself as a mask that has no seed."""
    image, masks = page_and()
    cv2.rectangle(image, (1200, 850), (1400, 1050), (0, 0, 0), 1)
    size = (1200, 1200)  # long enough that no line detector removes the 200 px frame
    side = zeros()
    side[900:1000, 1195:1210] = True  # covers part of the frame's left side
    (frame,) = np.moveaxis(oracle.complete_structure_mask(image, side[:, :, None], size), 2, 0)
    # precondition: the frame has no seed, so the old code keeps it as it is
    alone = oracle.complete_structure_mask(image, frame[:, :, None], size)[:, :, 0]
    assert np.array_equal(alone, frame) and frame.any()
    stacked = np.concatenate([masks, side[:, :, None], frame[:, :, None]], axis=2)
    # and the old code does merge the two: one mask fewer comes out
    assert oracle.complete_structure_mask(image, stacked, size).shape[2] == stacked.shape[2] - 1
    return image, stacked, size


def case_nested():
    outer, inner = zeros(), zeros()
    outer[300:500, 300:500] = True
    inner[380:420, 470:490] = True
    return (*page_and(outer, inner), LEGACY_SIZE)


def case_page_edges():
    image, masks = page_and()
    cv2.rectangle(image, (1560, 0), (1599, 30), (0, 0, 0), -1)
    corner, white_edge = zeros(), zeros()
    corner[0:40, 1550:1600] = True
    white_edge[1150:1200, 0:60] = True
    return image, np.concatenate([masks, corner[:, :, None], white_edge[:, :, None]], axis=2), LEGACY_SIZE


def case_many_seeds():
    image, masks = page_and()
    cv2.rectangle(image, (700, 950), (820, 1070), (0, 0, 0), -1)  # 14 641 dark pixels
    big = zeros()
    big[940:1080, 690:830] = True
    return image, np.concatenate([masks, big[:, :, None]], axis=2), LEGACY_SIZE


def case_hundred_masks():
    page = cv2.imread(str(TEST_PAGE_PNG), cv2.IMREAD_COLOR)[1500:2700, 300:1900].copy()
    rng = np.random.default_rng(7)
    masks = np.zeros(page.shape[:2] + (100,), bool)
    for i in range(100):
        y, x = rng.integers(0, 1100), rng.integers(0, 1500)
        h, w = rng.integers(10, 100), rng.integers(10, 100)
        masks[y:y + h, x:x + w, i] = rng.random((min(h, 1200 - y), min(w, 1600 - x))) > 0.3
    return page, masks, (220, 220)


CASES = {
    "legacy": case_legacy,
    "empty mask": case_empty_mask,
    "no seed": case_no_seed,
    "identical masks": case_identical_masks,
    "duplicate across kinds": case_duplicate_across_kinds,
    "nested": case_nested,
    "page edges": case_page_edges,
    "more than 1000 seeds": case_many_seeds,
    "100 masks": case_hundred_masks,
}


def test_binarize_lut_matches_float_expression():
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    page = cv2.imread(str(TEST_PAGE_PNG), cv2.IMREAD_COLOR)

    for image in (bgr, gray, page):
        assert np.array_equal(
            ocs._binarize_image_fast(image, 0.72), oracle._binarize_image_fast(image, 0.72)
        )


@pytest.mark.parametrize("name", list(CASES))
def test_expansion_matches_1_7_0(name):
    image, masks, size = CASES[name]()

    expected = oracle.complete_structure_mask(image, masks, size)
    actual = ocs.complete_structure_mask(image, masks, size)

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("name", list(CASES))
def test_expand_box_masks_items_match_full_masks(name):
    image, masks, size = CASES[name]()
    boxes, crops = zip(*(box_of(masks[:, :, i]) for i in range(masks.shape[2])))

    items = ocs._expand_box_masks(image, boxes, crops, size)

    expected = oracle.complete_structure_mask(image, masks, size)
    assert len(items) == expected.shape[2]
    for k, item in enumerate(items):
        page = np.zeros(image.shape[:2], bool)
        if item is not None:
            (y0, x0, y1, x1), crop = item
            assert all(isinstance(v, np.int64) for v in (y0, x0, y1, x1))
            page[y0:y1, x0:x1] = crop
        assert np.array_equal(page, expected[:, :, k]), k
