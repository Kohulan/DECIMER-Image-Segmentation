"""With the real model, the box route gives the segments of 1.7.0, and the file route gives the
segments of single pages at every batch size (docs/design/2026-12-08-speed.md, section 5).

The other identity tests use synthetic masks; these use the model's own masks.
"""

import numpy as np
import pypdfium2 as pdfium
import pytest

from decimer_segmentation import decimer_segmentation as ds
from tests import oracle_postprocess as oracle
from tests.golden import REPO_ROOT, golden_pages

pytestmark = pytest.mark.requires_model

# Five pages: four dense patent pages (many structures each) and the test page.
FIVE_PAGES = [("KR102075885B1.pdf", index) for index in (9, 10, 11, 12)] + [("test_page.pdf", 0)]


def assert_same_segments(actual, expected):
    segments, bboxes = actual
    want_segments, want_bboxes = expected
    assert len(segments) == len(want_segments)
    for segment, want in zip(segments, want_segments):
        assert segment.dtype == want.dtype and segment.shape == want.shape
        assert np.array_equal(segment, want)
    assert [tuple(box) for box in bboxes] == [tuple(box) for box in want_bboxes]
    assert [tuple(map(type, box)) for box in bboxes] == [tuple(map(type, box)) for box in want_bboxes]


@pytest.fixture(scope="module")
def pages():
    return golden_pages()


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("page", ["blank", "caffeine", "test_page_p001"])
def test_real_detections_match_1_7_0(pages, page, expand):
    image = pages[page]
    expected = oracle.oracle_segment(image, ds.get_model().detect([image])[0], expand)

    actual = ds.segment_chemical_structures(image, expand=expand, return_bboxes=True)

    assert_same_segments(actual, expected)


@pytest.fixture(scope="module")
def five_page_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "five_pages.pdf"
    sources = {name: pdfium.PdfDocument(str(REPO_ROOT / "Validation" / name)) for name, _ in FIVE_PAGES}
    document = pdfium.PdfDocument.new()
    try:
        for name, index in FIVE_PAGES:
            document.import_pages(sources[name], [index])
        document.save(str(path))
    finally:
        document.close()
        for source in sources.values():
            source.close()
    return str(path)


@pytest.fixture(scope="module")
def unbatched(five_page_pdf):
    return ds.segment_chemical_structures_from_file(
        five_page_pdf, return_bboxes=True, return_page_numbers=True, batch_size=1
    )


@pytest.mark.slow
def test_file_route_matches_single_pages(five_page_pdf, unbatched):
    want_segments, want_bboxes, want_numbers = [], [], []
    for image, number in ds._load_pdf_pages(five_page_pdf):
        segments, bboxes = ds.segment_chemical_structures(image, return_bboxes=True)
        want_segments += segments
        want_bboxes += bboxes
        want_numbers += [number] * len(segments)

    segments, bboxes, numbers = unbatched

    assert len(set(want_numbers)) >= 4, "the test pages should have structures on most pages"
    assert numbers == want_numbers
    assert_same_segments((segments, bboxes), (want_segments, want_bboxes))


@pytest.mark.slow
@pytest.mark.skipif(ds._keras_major() < 3, reason="batching is for Keras 3 only")
@pytest.mark.parametrize("batch_size", [2, 4])
def test_batch_sizes_give_the_same_file_results(monkeypatch, five_page_pdf, unbatched, batch_size):
    monkeypatch.setattr(ds, "BATCH_MODEL_MIN_PAGES", 1)  # so that 5 pages build the batch model
    try:
        segments, bboxes, numbers = ds.segment_chemical_structures_from_file(
            five_page_pdf, return_bboxes=True, return_page_numbers=True, batch_size=batch_size
        )
        assert batch_size in ds._batch_models, "the file was not batched"
    finally:
        ds._batch_models.pop(batch_size, None)  # 1.2 GB each; the batch-1 model stays

    want_segments, want_bboxes, want_numbers = unbatched
    assert numbers == want_numbers
    assert_same_segments((segments, bboxes), (want_segments, want_bboxes))
