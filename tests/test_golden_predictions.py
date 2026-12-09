"""The prediction (boxes) of segment_chemical_structures() is the one 1.6.0 made.

The reference boxes in tests/data/golden_boxes_1.6.0.json were made with 1.6.0 on TensorFlow 2.15.1
(see tests/golden.py). On another machine, rounding can move a box edge, so a box edge may differ
by DECIMER_GOLDEN_TOLERANCE_PX pixels (default 2). On the machine that made the reference, run
with DECIMER_GOLDEN_TOLERANCE_PX=0: there any difference is a change.
"""

import json
import os

import pytest

from tests.golden import GOLDEN_JSON, assert_boxes_match, golden_pages, predict_boxes

GOLDEN = json.loads(GOLDEN_JSON.read_text())
TOLERANCE = int(os.environ.get("DECIMER_GOLDEN_TOLERANCE_PX", "2"))


@pytest.fixture(scope="module")
def predictions():
    return {name: predict_boxes(image) for name, image in golden_pages().items()}


@pytest.mark.requires_model
@pytest.mark.parametrize("mode", ["expand", "noexpand"])
@pytest.mark.parametrize("page", sorted(GOLDEN["pages"]))
def test_prediction_matches_1_6_0(predictions, page, mode):
    assert_boxes_match(predictions[page][mode], GOLDEN["pages"][page][mode], TOLERANCE)
