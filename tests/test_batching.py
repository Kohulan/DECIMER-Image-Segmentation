"""Batching pages per model call, on Keras 3, for files where it pays (docs/design/2026-12-08-speed.md S5)."""

import os

import numpy as np
import pytest
import tensorflow as tf

from decimer_segmentation import decimer_segmentation as ds
from tests.golden import LEGACY_PAGE_PNG, TEST_PAGE_PNG, golden_pages


class FakeModel:
    """Finds one 10 x 10 structure in the top left corner of every page; records its calls."""

    def __init__(self, batch):
        self.batch, self.calls = batch, []

    def detect_boxes(self, images):
        assert len(images) == self.batch
        self.calls.append(len(images))
        return [{"rois": np.array([[0, 0, 10, 10]], np.int32), "class_ids": np.ones(1, np.int32),
                 "scores": np.ones(1), "box_masks": [np.ones((10, 10), bool)]} for _ in images]


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """A file of N tiny pages, the batch-1 model, and recorders for the batch models built."""
    state = type("State", (), {})()
    state.single = FakeModel(1)
    state.built = {}
    state.path = str(tmp_path / "paper.pdf")
    open(state.path, "wb").close()

    def pages(path, backend):
        for number in range(1, state.pages + 1):
            yield np.full((40, 40, 3), 255, np.uint8), number

    def build(size):
        state.built.setdefault(size, FakeModel(size))
        return state.built[size]

    monkeypatch.setattr(ds, "_batch_models", {})
    monkeypatch.setattr(ds, "_keras_major", lambda: 3)
    monkeypatch.setattr(ds, "_count_pages", lambda path, backend: state.pages)
    monkeypatch.setattr(ds, "_iter_images_from_file", pages)
    monkeypatch.setattr(ds, "get_model", lambda: state.single)
    monkeypatch.setattr(ds, "_build_batch_model", build)
    return state


def run(fakes, pages, **kwargs):
    fakes.pages = pages
    _, page_numbers = ds.segment_chemical_structures_from_file(
        fakes.path, expand=False, return_page_numbers=True, **kwargs
    )
    assert page_numbers == list(range(1, pages + 1))


def test_batch_rule():
    original = ds._batch_models
    try:
        ds._batch_models = {}
        for keras, pages, batch, expected in [
            (3, 31, 4, 1), (3, 32, 4, 4), (3, 100, 1, 1), (2, 100, 4, 1), (3, 3, 4, 1),
        ]:
            assert ds._choose_batch_size(pages, batch, keras) == expected, (keras, pages, batch)
        ds._batch_models = {4: object()}
        assert ds._choose_batch_size(4, 4, 3) == 4
        assert ds._choose_batch_size(3, 4, 3) == 1
        assert ds._choose_batch_size(4, 2, 3) == 1  # no model for batch size 2 yet
    finally:
        ds._batch_models = original


def test_a_short_file_builds_no_batch_model(fakes):
    run(fakes, 31)

    assert fakes.built == {}
    assert fakes.single.calls == [1] * 31


def test_a_long_file_builds_and_uses_the_batch_model(fakes):
    run(fakes, 34)  # 8 full batches and one padded

    assert list(fakes.built) == [4]
    assert fakes.built[4].calls == [4] * 9
    assert fakes.single.calls == []


def test_once_built_the_batch_model_serves_short_files(fakes):
    run(fakes, 32)
    ds._batch_models[4] = fakes.built[4]  # what the real builder caches
    run(fakes, 5)

    assert fakes.built[4].calls == [4] * 8 + [4, 4]
    assert fakes.single.calls == []


def test_keras_2_never_batches(fakes, monkeypatch):
    monkeypatch.setattr(ds, "_keras_major", lambda: 2)
    run(fakes, 40)

    assert fakes.built == {}
    assert len(fakes.single.calls) == 40


def test_batch_size_1_turns_batching_off(fakes):
    run(fakes, 40, batch_size=1)

    assert fakes.built == {}


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_batch_size_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="batch_size"):
        ds.segment_chemical_structures_from_file("no such file.pdf", batch_size=bad)


def test_reset_clears_batch_models(monkeypatch):
    monkeypatch.setattr(ds, "_batch_models", {4: object()})

    ds.reset_model()

    assert ds._batch_models == {}


def test_keras_major_matches_the_setup():
    legacy = os.environ.get("TF_USE_LEGACY_KERAS", "").lower() in ("1", "true")
    new_tf = tuple(int(part) for part in tf.__version__.split(".")[:2]) >= (2, 16)

    assert ds._keras_major() == (3 if new_tf and not legacy else 2)


@pytest.mark.requires_model
@pytest.mark.slow
@pytest.mark.skipif(ds._keras_major() < 3, reason="batching is for Keras 3 only")
def test_padded_batches_match_single_pages():
    import cv2

    images = list(golden_pages().values()) + [
        cv2.imread(str(LEGACY_PAGE_PNG), cv2.IMREAD_COLOR),
        cv2.imread(str(TEST_PAGE_PNG), cv2.IMREAD_COLOR)[:1800],
    ]
    pages = [(image, number) for number, image in enumerate(images, start=1)]
    try:
        batched = list(ds._segment_pages(iter(pages), 4, expand=True))
        single = list(ds._segment_pages(iter(pages), 1, expand=True))
    finally:
        ds.reset_model()

    assert [number for *_, number in batched] == [1, 2, 3, 4, 5]
    for (segments, bboxes, _), (want_segments, want_bboxes, _) in zip(batched, single):
        assert len(segments) == len(want_segments)
        assert all(np.array_equal(a, b) for a, b in zip(segments, want_segments))
        assert [tuple(map(int, b)) for b in bboxes] == [tuple(map(int, b)) for b in want_bboxes]


@pytest.mark.parametrize("keras, batch_size", [(2, 4), (3, 1)])
def test_no_page_count_when_batching_is_off(fakes, monkeypatch, keras, batch_size):
    monkeypatch.setattr(ds, "_keras_major", lambda: keras)

    def count(path, backend):
        raise AssertionError("the PDF was opened only to count its pages")

    monkeypatch.setattr(ds, "_count_pages", count)

    run(fakes, 5, batch_size=batch_size)
