"""Box-sized masks inside the model wrapper give exactly the full-page masks of 1.7.0."""

import numpy as np
import pytest

from decimer_segmentation.mrcnn import model as modellib
from decimer_segmentation.mrcnn import utils
from tests import oracle_postprocess as oracle

PAGE = (700, 500, 3)  # (H, W, C) of the original image


def synthetic_detections(seed):
    """Raw model output for PAGE: real boxes, zero-area boxes, a box at the page edge, padding rows."""
    rng = np.random.default_rng(seed)
    molded, window, _, _, _ = utils.resize_image(
        np.zeros(PAGE, np.uint8), min_dim=800, max_dim=1024, mode="square"
    )
    wy1, wx1, wy2, wx2 = utils.norm_boxes(np.array(window), molded.shape[:2])
    rows = []
    for _ in range(12):
        y1, y2 = np.sort(rng.uniform(wy1, wy2, 2))
        x1, x2 = np.sort(rng.uniform(wx1, wx2, 2))
        rows.append([y1, x1, y2, x2, 1, rng.uniform(0.75, 1.0)])
    rows.append([wy1, wx1, wy2, wx2, 1, 0.9])  # the whole page, edge to edge
    rows.append([0.4, 0.4, 0.4, 0.6, 1, 0.8])  # zero height: dropped
    rows.insert(3, [0.3, 0.3, 0.30001, 0.30001, 1, 0.85])  # rounds to zero area: dropped
    detections = np.zeros((100, 6), np.float32)
    detections[: len(rows)] = rows
    mrcnn_mask = rng.uniform(0, 1, (100, 28, 28, 2)).astype(np.float32)
    return detections, mrcnn_mask, PAGE, molded.shape, np.array(window)


def stub():
    """A MaskRCNN that was never built: unmold_detections needs no Keras model."""
    return modellib.MaskRCNN.__new__(modellib.MaskRCNN)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unmold_matches_1_7_0(seed):
    raw = synthetic_detections(seed)

    expected = oracle.unmold_detections(None, *raw)
    actual = stub().unmold_detections(*raw)

    for want, got in zip(expected, actual):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        assert np.array_equal(got, want)
    assert actual[3].flags.c_contiguous == expected[3].flags.c_contiguous


def test_unmold_without_detections():
    detections, mrcnn_mask, page, molded, window = synthetic_detections(0)
    detections[:] = 0

    *_, masks = stub().unmold_detections(detections, mrcnn_mask, page, molded, window)

    assert masks.shape == PAGE[:2] + (0,)
    assert masks.dtype == np.float64


@pytest.mark.parametrize("seed", [0, 1])
def test_box_masks_fill_the_full_masks(seed):
    raw = synthetic_detections(seed)

    boxes, class_ids, scores, box_masks = modellib.MaskRCNN._unmold_boxes(*raw)
    expected = oracle.unmold_detections(None, *raw)

    assert np.array_equal(boxes, expected[0])
    assert all(m.shape == (b[2] - b[0], b[3] - b[1]) and m.dtype == bool
               for b, m in zip(boxes, box_masks))
    full = modellib._full_masks(boxes, box_masks, PAGE)
    assert full.dtype == expected[3].dtype and np.array_equal(full, expected[3])


@pytest.mark.requires_model
def test_detect_boxes_agrees_with_detect():
    from decimer_segmentation import decimer_segmentation as ds
    from tests.golden import golden_pages

    page = golden_pages()["test_page_p001"]
    model = ds.get_model()

    (full,) = model.detect([page])
    (boxed,) = model.detect_boxes([page])

    for key in ("rois", "class_ids", "scores"):
        assert np.array_equal(boxed[key], full[key])
    assert np.array_equal(modellib._full_masks(boxed["rois"], boxed["box_masks"], page.shape),
                          full["masks"])
