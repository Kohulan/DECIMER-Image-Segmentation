"""For a file, rendering, the model and the post-processing run at the same time (speed design S6).

Only the calling thread calls the model; results keep page order; an error anywhere is raised in the
caller, with every thread stopped and the PDF closed.
"""

import random
import threading
import time

import numpy as np
import pytest

from decimer_segmentation import decimer_segmentation as ds
from tests.helpers import make_pdf


class FakeModel:
    """One 10 x 10 structure per page; records the thread of every call and the pages it saw."""

    def __init__(self, on_call=None):
        self.threads, self.seen, self.on_call = [], [], on_call

    def detect_boxes(self, images):
        self.threads.append(threading.get_ident())
        number = int(images[0][0, 0, 0])  # each fake page carries its number in its first pixel
        self.seen.append(number)
        if self.on_call:
            self.on_call(number)
        return [{"rois": np.array([[0, 0, 10, 10]], np.int32), "class_ids": np.ones(1, np.int32),
                 "scores": np.ones(1), "box_masks": [np.ones((10, 10), bool)]}]


def numbered_page(number):
    page = np.full((40, 40, 3), 255, np.uint8)
    page[0, 0] = number
    return page


@pytest.fixture
def file_of(monkeypatch, tmp_path):
    """Make segment_chemical_structures_from_file see `pages` fake pages, rendered by `render`."""

    def install(pages, render=None):
        path = tmp_path / "paper.pdf"
        path.write_bytes(b"")

        def iterate(file_path, backend):
            for number in range(1, pages + 1):
                if render:
                    render(number)
                yield numbered_page(number), number

        monkeypatch.setattr(ds, "_count_pages", lambda *args: pages)
        monkeypatch.setattr(ds, "_iter_images_from_file", iterate)
        return str(path)

    return install


def segment(path):
    return ds.segment_chemical_structures_from_file(
        path, expand=False, return_page_numbers=True, batch_size=1
    )


def test_results_keep_page_order_with_uneven_post_processing(monkeypatch, file_of):
    model = FakeModel()
    monkeypatch.setattr(ds, "get_model", lambda: model)
    postprocess = ds._postprocess_page

    def slow(image, result, expand):
        time.sleep(random.uniform(0, 0.03))
        return postprocess(image, result, expand)

    monkeypatch.setattr(ds, "_postprocess_page", slow)

    _, page_numbers = segment(file_of(12))

    assert page_numbers == list(range(1, 13))
    assert model.seen == list(range(1, 13))


def test_only_the_calling_thread_calls_the_model(monkeypatch, file_of):
    model = FakeModel()
    monkeypatch.setattr(ds, "get_model", lambda: model)

    segment(file_of(6))

    assert set(model.threads) == {threading.get_ident()}


def test_post_processing_overlaps_the_next_model_call(monkeypatch, file_of):
    """Page 1 is post-processed while the model looks at page 2."""
    page_2_at_model = threading.Event()
    model = FakeModel(on_call=lambda number: number == 2 and page_2_at_model.set())
    monkeypatch.setattr(ds, "get_model", lambda: model)
    postprocess = ds._postprocess_page
    overlapped = []

    def waiting(image, result, expand):
        if int(image[0, 0, 0]) == 1:
            overlapped.append(page_2_at_model.wait(timeout=5))
        return postprocess(image, result, expand)

    monkeypatch.setattr(ds, "_postprocess_page", waiting)

    segment(file_of(3))

    assert overlapped == [True]


def test_rendering_overlaps_the_model(monkeypatch, file_of):
    """Page 2 is rendered while the model looks at page 1."""
    page_2_rendered = threading.Event()
    overlapped = []
    model = FakeModel(on_call=lambda number: number == 1 and overlapped.append(
        page_2_rendered.wait(timeout=5)))
    monkeypatch.setattr(ds, "get_model", lambda: model)

    segment(file_of(3, render=lambda number: number == 2 and page_2_rendered.set()))

    assert overlapped == [True]


@pytest.fixture
def pdf_record(monkeypatch):
    """Counts PDF documents opened and closed by the pdfium backend."""
    record = {"opened": 0, "closed": 0}
    real_open = ds._open_pdf_pdfium

    class Counted:
        def __init__(self, document):
            self._document = document

        def __len__(self):
            return len(self._document)

        def __getitem__(self, index):
            return self._document[index]

        def close(self):
            record["closed"] += 1
            self._document.close()

    def open_pdf(path):
        record["opened"] += 1
        return Counted(real_open(path))

    monkeypatch.setattr(ds, "_open_pdf_pdfium", open_pdf)
    return record


def threads_after(before):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        extra = [t for t in threading.enumerate() if t not in before and t.is_alive()]
        if not extra:
            return []
        time.sleep(0.05)
    return extra


def test_error_in_post_processing_raises_and_closes_the_pdf(monkeypatch, tmp_path, pdf_record):
    path = tmp_path / "paper.pdf"
    make_pdf(path, 3)
    monkeypatch.setattr(ds, "get_model", lambda: FakeModel())
    monkeypatch.setattr(ds, "_prepare_image", lambda image: numbered_page(1) if image is not None else None)
    calls = []

    def failing(image, result, expand):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("post-processing failed on page 2")
        return [], []

    monkeypatch.setattr(ds, "_postprocess_page", failing)
    before = threading.enumerate()

    with pytest.raises(RuntimeError, match="page 2"):
        ds.segment_chemical_structures_from_file(str(path), batch_size=1)

    assert pdf_record["closed"] == pdf_record["opened"]  # the page count and the pages
    assert not ds._pdf_lock.locked()
    assert threads_after(before) == []


def test_render_error_raises(monkeypatch, file_of):
    model = FakeModel()
    monkeypatch.setattr(ds, "get_model", lambda: model)

    def render(number):
        if number == 3:
            raise RuntimeError("page 3 is damaged")

    before = threading.enumerate()
    with pytest.raises(RuntimeError, match="page 3 is damaged"):
        segment(file_of(5, render=render))

    assert threads_after(before) == []


def test_two_threads_at_once(monkeypatch, file_of):
    model = FakeModel()
    monkeypatch.setattr(ds, "get_model", lambda: model)
    path = file_of(8)
    results = {}

    def run(name):
        results[name] = segment(path)[1]

    threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert results == {"a": list(range(1, 9)), "b": list(range(1, 9))}


class PagesWithFailingClose:
    """Two fake pages whose close() raises, like a PDF whose document cannot be closed."""

    def __init__(self):
        self.pages = iter([(numbered_page(1), 1), (numbered_page(2), 2)])
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.pages)

    def close(self):
        self.closed = True
        raise RuntimeError("close failed")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_error_and_a_failing_close_raise_without_a_hang(monkeypatch):
    monkeypatch.setattr(ds, "get_model", lambda: FakeModel())
    prepare = ds._prepare_image

    def fail_on_page_2(image):
        if image[0, 0, 0] == 2:
            raise ValueError("page 2 cannot be prepared")
        return prepare(image)

    monkeypatch.setattr(ds, "_prepare_image", fail_on_page_2)
    pages, outcome = PagesWithFailingClose(), []

    def run():
        try:
            list(ds._segment_pages(pages, 1, expand=False))
        except BaseException as error:  # noqa: B036 - recorded for the assertions
            outcome.append(error)

    caller = threading.Thread(target=run, daemon=True)
    caller.start()
    caller.join(timeout=10)

    assert not caller.is_alive(), "the call hangs"
    assert pages.closed
    assert [type(error) for error in outcome] == [ValueError]


def test_the_pages_are_closed_when_the_caller_stops_early(monkeypatch, tmp_path):
    closed = []

    class FailingSegments:
        def __iter__(self):
            raise RuntimeError("the caller stops here")

    def segment_pages(pages, size, expand):
        try:
            yield FailingSegments(), [], 1
            yield [], [], 2
        finally:
            closed.append(True)  # stops the threads and closes the PDF in the real one

    monkeypatch.setattr(ds, "_segment_pages", segment_pages)
    monkeypatch.setattr(ds, "_count_pages", lambda *args: 2)
    monkeypatch.setattr(ds, "_iter_images_from_file", lambda *args: iter([]))
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"")

    with pytest.raises(RuntimeError, match="the caller stops here") as error:
        ds.segment_chemical_structures_from_file(str(path), batch_size=1)

    # The traceback is still alive here, as in a notebook after an error. The generator must be
    # closed anyway (CPython frees the loop's iterator when the error leaves the function; a
    # generator kept in a local variable would stay open with its threads and PDF).
    assert error.traceback and closed == [True]
