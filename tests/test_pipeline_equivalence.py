"""segment_chemical_structures on box-sized masks gives exactly what 1.7.0 gave (the oracle).

The fake model's detect() fails: the pipeline must use detect_boxes() only, never full-page masks.
"""

import cv2
import numpy as np
import pytest

from decimer_segmentation import decimer_segmentation as ds
from tests import oracle_postprocess as oracle
from tests.test_expansion_equivalence import CASES


class BoxOnlyModel:
    """Returns the given detections from detect_boxes(); detect() is not to be used."""

    def __init__(self, rois, masks):
        self.rois, self.masks = rois, masks

    def detect(self, images, verbose=0):
        raise AssertionError("the full-page route was used")

    def full_result(self):
        return {"rois": self.rois, "masks": self.masks,
                "scores": np.ones(len(self.rois)), "class_ids": np.ones(len(self.rois), np.int32)}

    def detect_boxes(self, images):
        return [{
            "rois": self.rois,
            "class_ids": np.ones(len(self.rois), np.int32),
            "scores": np.ones(len(self.rois)),
            "box_masks": [self.masks[y1:y2, x1:x2, i] for i, (y1, x1, y2, x2) in enumerate(self.rois)],
        }]


def rois_around(masks, pad=6):
    """A box around each mask, a few pixels larger, as the model's rois are; any box for an empty one."""
    height, width = masks.shape[:2]
    rois = []
    for i in range(masks.shape[2]):
        rows = np.flatnonzero(masks[:, :, i].any(axis=1))
        cols = np.flatnonzero(masks[:, :, i].any(axis=0))
        if rows.size == 0:
            rois.append([10, 10, 60, 60])
        else:
            rois.append([max(0, rows[0] - pad), max(0, cols[0] - pad),
                         min(height, rows[-1] + 1 + pad), min(width, cols[-1] + 1 + pad)])
    return np.array(rois, dtype=np.int32).reshape(-1, 4)


def assert_same(actual, expected):
    (segments, bboxes), (want_segments, want_bboxes) = actual, expected
    assert len(segments) == len(want_segments)
    for got, want in zip(segments, want_segments):
        assert got.dtype == want.dtype and got.shape == want.shape
        assert np.array_equal(got, want)
    for got, want in zip(bboxes, want_bboxes):
        assert tuple(int(v) for v in got) == tuple(int(v) for v in want)
        assert [type(v) for v in got] == [type(v) for v in want]


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("name", list(CASES) + ["no detections"])
def test_pipeline_matches_1_7_0(monkeypatch, name, expand):
    if name == "no detections":
        image, masks = CASES["legacy"]()[0], np.zeros((1200, 1600, 0), bool)
    else:
        image, masks, _ = CASES[name]()
    model = BoxOnlyModel(rois_around(masks), masks)
    monkeypatch.setattr(ds, "get_model", lambda: model)

    actual = ds.segment_chemical_structures(image, expand=expand, return_bboxes=True)

    assert_same(actual, oracle.oracle_segment(image, model.full_result(), expand))


@pytest.mark.parametrize("convert", [cv2.COLOR_BGR2GRAY, cv2.COLOR_BGR2BGRA], ids=["gray", "bgra"])
def test_gray_and_bgra_inputs_match_bgr(monkeypatch, convert):
    image, masks, _ = CASES["legacy"]()
    model = BoxOnlyModel(rois_around(masks), masks)
    monkeypatch.setattr(ds, "get_model", lambda: model)
    other = cv2.cvtColor(image, convert)
    as_bgr = cv2.cvtColor(other, cv2.COLOR_GRAY2BGR if convert == cv2.COLOR_BGR2GRAY else cv2.COLOR_BGRA2BGR)

    actual = ds.segment_chemical_structures(other, expand=True, return_bboxes=True)

    assert_same(actual, ds.segment_chemical_structures(as_bgr, expand=True, return_bboxes=True))
