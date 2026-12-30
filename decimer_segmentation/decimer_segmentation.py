"""
DECIMER Segmentation - Optimized Production Implementation

This Software is under the MIT License
Refer to LICENSE or https://opensource.org/licenses/MIT for more information
Written by ©Kohulan Rajan 2020
Optimized for production performance 2024

Performance Optimizations Applied:
- Model warmup to eliminate cold-start latency
- Reduced proposal count (POST_NMS_ROIS_INFERENCE: 1000→500)
- TensorFlow graph optimizations

Importing this module does not download or load the model. get_model() does that
the first time it is needed (the first segmentation, or an explicit call to
get_model()), and keeps the model for later calls.
"""

from __future__ import annotations

import os

# =============================================================================
# Environment variables, BEFORE importing TensorFlow. A value the user set is kept.
# =============================================================================
# TF_CUDNN_USE_AUTOTUNE is left alone: cuDNN autotuning is on by default in TensorFlow.
# TF_ENABLE_ONEDNN_OPTS is left alone: TensorFlow turns oneDNN on only for CPUs where it helps.
# Forced on, TF 2.22 runs oneDNN's reference convolutions on CPUs without AVX-512 (minutes a page).
# TF_CPP_MIN_LOG_LEVEL is only a default: quieter TensorFlow C++ logs, unless the user chose a level.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import collections
import contextlib
import copy
import importlib
import logging
import numbers
import queue
from typing import List, Tuple, Union, Optional
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import argparse
import cv2
import numpy as np
import pystow
import tensorflow as tf

from .optimized_complete_structure import complete_structure_mask
from .optimized_complete_structure import _expand_items, _items_to_masks, _tight
from .mrcnn import model as modellib
from .mrcnn import visualize
from .mrcnn import moldetect

# The package only logs; setting up logging (handlers, level) is the application's job.
logger = logging.getLogger(__name__)

# Constants
MODEL_DOWNLOAD_URL = (
    "https://zenodo.org/record/10663579/files/mask_rcnn_molecule.h5?download=1"
)
MODEL_FILENAME = "mask_rcnn_molecule.h5"
MODEL_MD5 = "edd1e6e469cfff7efa6bf8c38441a529"  # Zenodo's checksum and size (bytes) of MODEL_FILENAME
MODEL_SIZE = 272650600

# PDF pages are rendered at this resolution, by one of these libraries (pdf_backend).
PDF_RENDER_DPI = 300
PDF_BACKENDS = ("pdfium", "pymupdf")
DEFAULT_PDF_BACKEND = "pdfium"

# Global model instance with thread-safe lazy loading
_model: Optional[modellib.MaskRCNN] = None
_model_lock = threading.Lock()
_model_warmed_up: bool = False

# Neither PDFium nor PyMuPDF is thread-safe: one PDF is rendered at a time per process.
_pdf_lock = threading.Lock()

# Models that take several pages per call (Keras 3 only), by batch size; guarded by _model_lock.
_batch_models: dict = {}
# A file builds a batch model only if it has at least this many pages: building one costs about
# 10 s and 1.2 GB once, and saves about 0.15 to 0.35 s per page after that.
BATCH_MODEL_MIN_PAGES = 32
DEFAULT_BATCH_SIZE = 4


class InferenceConfig(moldetect.MolDetectConfig):
    """
    Optimized inference configuration for MRCNN model.

    Reduced proposal counts provide ~1.5-2x speedup with minimal accuracy impact.
    """

    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    DETECTION_MIN_CONFIDENCE = 0.75

    # PERFORMANCE: Reduced from defaults for faster inference
    POST_NMS_ROIS_INFERENCE = 500  # Default: 1000
    DETECTION_MAX_INSTANCES = 100  # Default: 100
    PRE_NMS_LIMIT = 6000  # Default: 6000

    def __init__(self):
        super().__init__()


_inference_config = InferenceConfig()


def get_model() -> modellib.MaskRCNN:
    """
    Thread-safe lazy loading of the MRCNN model with warmup.

    Returns:
        modellib.MaskRCNN: Loaded and warmed-up model with trained weights
    """
    global _model, _model_warmed_up

    if _model is not None and _model_warmed_up:
        return _model

    with _model_lock:
        if _model is not None and _model_warmed_up:
            return _model

        _model = _load_model_internal()

        if not _model_warmed_up:
            _warmup_model(_model)
            _model_warmed_up = True

        return _model


def _load_model_internal() -> modellib.MaskRCNN:
    """Load model with TensorFlow optimizations."""
    return _build_model(_inference_config)


def _build_model(config) -> modellib.MaskRCNN:
    """Build an inference model for `config` and load the trained weights (downloaded if missing).

    The model gets its own copy of `config` (see _own_copy), so a change to model.config reaches
    neither the package's settings nor a model built later. Change settings with
    set_inference_config() and reset_model(): the detection and NMS settings are fixed in the
    model's graph when it is built, so a change on model.config does not reach them.
    """

    # PERFORMANCE: Enable graph optimizations
    try:
        tf.config.optimizer.set_experimental_options(
            {
                "layout_optimizer": True,
                "constant_folding": True,
                "shape_optimization": True,
                "remapping": True,
                "arithmetic_optimization": True,
                "dependency_optimization": True,
                "loop_optimization": True,
                "function_optimization": True,
                "debug_stripper": True,
            }
        )
    except Exception as e:
        logger.debug(f"Some optimizer options not available: {e}")

    model_path = pystow.join("DECIMER-Segmentation_model")
    weights_path = os.path.join(model_path, MODEL_FILENAME)
    logger.debug("Model path: %s", model_path)
    if not os.path.exists(weights_path):
        logger.info("Downloading model weights...")
        download_trained_weights(MODEL_DOWNLOAD_URL, str(model_path), md5=MODEL_MD5)
        logger.info("Successfully downloaded the segmentation model weights!")

    model = modellib.MaskRCNN(mode="inference", model_dir=".", config=_own_copy(config))
    try:
        model.load_weights(weights_path, by_name=True)
    except OSError:
        # Up to 1.7.2 a killed download left a weights file cut short. Only a file shorter than the weights is
        # replaced: a complete file that does not load is kept, and the error is raised.
        try:
            complete = os.path.getsize(weights_path) >= MODEL_SIZE
        except FileNotFoundError:  # another process removed the cut file after this one saw it
            complete = False
        if complete:
            raise
        logger.warning("The weights file %s is cut short; downloading it again.", weights_path)
        with contextlib.suppress(FileNotFoundError):  # another process that started together removed it first
            os.remove(weights_path)
        download_trained_weights(MODEL_DOWNLOAD_URL, str(model_path), md5=MODEL_MD5)
        model.load_weights(weights_path, by_name=True)

    return model


def _own_copy(config):
    """A copy of `config` that shares no setting with it: every setting (Config.to_dict(), with
    the arrays and lists Config keeps on the class) is copied, so a change in place stays there."""
    clone = copy.copy(config)
    for name, value in config.to_dict().items():
        setattr(clone, name, copy.deepcopy(value))
    return clone


def _keras_major() -> int:
    """The major version of the Keras that the model is built with (tensorflow.keras).

    2 on TensorFlow <= 2.15, and on newer TensorFlow with TF_USE_LEGACY_KERAS=1 (tf-keras);
    3 on TensorFlow >= 2.16.
    """
    package = modellib.KL.Layer.__module__.split(".")[0]
    return int(importlib.import_module(package).__version__.split(".")[0])


def _build_batch_model(batch_size: int) -> modellib.MaskRCNN:
    """A model that takes `batch_size` pages per call, with the current inference settings."""
    config = copy.copy(_inference_config)
    config.IMAGES_PER_GPU = batch_size
    config.BATCH_SIZE = batch_size * config.GPU_COUNT
    return _build_model(config)


def _get_batch_model(batch_size: int) -> modellib.MaskRCNN:
    """The batch model for `batch_size`, built on first use and kept until reset_model()."""
    with _model_lock:
        if batch_size not in _batch_models:
            _batch_models[batch_size] = _build_batch_model(batch_size)
        return _batch_models[batch_size]


def _choose_batch_size(count_pages, batch_size: int, keras_major: Optional[int] = None) -> int:
    """How many pages per model call a file gets: 1 or batch_size.

    Batches only on Keras 3 (on Keras 2 a batch can change the raw scores in the last float
    digit), only for files with at least batch_size pages, and only where it pays: if the batch
    model exists already, or if the file is long enough to pay for building it. `count_pages()`
    gives the page count; it is called only when batching is possible (for a PDF it opens the
    document once more).
    """
    if keras_major is None:
        keras_major = _keras_major()
    if batch_size == 1 or keras_major < 3:
        return 1
    pages = count_pages()
    if pages < batch_size:
        return 1
    if batch_size in _batch_models or pages >= BATCH_MODEL_MIN_PAGES:
        return batch_size
    return 1


def _check_batch_size(batch_size) -> None:
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, numbers.Integral)
        or batch_size < 1
    ):
        raise ValueError(f"batch_size must be a positive integer, not {batch_size!r}")


def _warmup_model(model: modellib.MaskRCNN) -> None:
    """
    Warm up model with dummy inference to eliminate cold-start latency.

    First inference triggers lazy initialization and can be 10-100x slower.
    """
    logger.info("Warming up model...")

    dummy_image = np.ones((1024, 1024, 3), dtype=np.uint8) * 255
    cv2.rectangle(dummy_image, (100, 100), (200, 200), (0, 0, 0), 2)

    try:
        _ = model.detect([dummy_image], verbose=0)
        logger.info("Model warmup complete")
    except Exception as e:
        logger.warning(f"Model warmup encountered issue: {e}")


def download_trained_weights(model_url: str, model_path: str, verbose=1, md5: Optional[str] = None) -> str:
    """Download the trained weights from `model_url` to MODEL_FILENAME in the folder `model_path`, if not there yet.

    The download goes to a temporary file in that folder, which gets the weights' name only when it is complete
    and, if `md5` is given, has that checksum. So no process sees a half-written or wrong weights file: not another
    process that loads the model at the same time, and not a later run after a killed download (that leaves only its
    temporary file).

    Args:
        model_url (str): where to download the trained weights from.
        model_path (str): the folder for the weights file.
        verbose (int): 0 hides the progress bar.
        md5 (str, optional): the MD5 checksum that the file must have, as hex digits.

    Returns:
        str: the path of the weights file.
    """
    weights_path = os.path.join(model_path, MODEL_FILENAME)
    if os.path.exists(weights_path):
        return weights_path
    partial_path = f"{weights_path}.{uuid.uuid4().hex}.part"
    os.makedirs(model_path, exist_ok=True)
    try:
        pystow.utils.download(
            model_url,
            partial_path,
            hexdigests={"md5": md5} if md5 else None,
            progress_bar=verbose > 0,
            tqdm_kwargs={"desc": f"Downloading {MODEL_FILENAME}"},
        )
        try:
            os.replace(partial_path, weights_path)
        except OSError:
            # Windows cannot replace a file that another process has open: that process put the weights there first.
            if not os.path.exists(weights_path):
                raise
    finally:
        with contextlib.suppress(OSError):  # an error here must not hide the error that ended the download
            os.remove(partial_path)
    return weights_path


def __getattr__(name: str):
    """Load the model when ``segmentation_model`` is accessed.

    Up to version 1.5.1 ``segmentation_model`` was a module-level variable that was
    set (the weights downloaded and loaded) when this module was imported. It now
    resolves to ``get_model()`` the first time it is read.
    """
    if name == "segmentation_model":
        return get_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def segment_chemical_structures_from_file(
    file_path: str,
    expand: bool = True,
    return_bboxes: bool = False,
    return_page_numbers: bool = False,
    *,
    pdf_backend: str = DEFAULT_PDF_BACKEND,
    batch_size: int = DEFAULT_BATCH_SIZE,
    **kwargs,
) -> Union[
    List[np.ndarray],
    Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]],
    Tuple[List[np.ndarray], List[int]],
    Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], List[int]],
]:
    """
    Segment chemical structures from a PDF or image file.

    Args:
        file_path: Path to input file (PDF or image)
        expand: Whether to expand masks to capture complete structures
        return_bboxes: Whether to return bounding boxes along with segments
        return_page_numbers: Whether to return 1-indexed page numbers per segment
        pdf_backend: The library that renders the pages of a PDF (ignored for
            images): "pdfium" (the default; pypdfium2, Apache-2.0 / BSD-3-Clause)
            or "pymupdf" (PyMuPDF, AGPL-3.0, which is not installed by default:
            pip install "decimer-segmentation[pdf]").
        batch_size: Pages per model call for long files (default 4; 1 turns batching off).
            Batching needs Keras 3 (TensorFlow 2.16 or newer; on older TensorFlow every page
            is a call of its own) and gives the same results on a CPU (on a GPU, cuDNN may
            choose another algorithm for a batch, so results can differ slightly). A file is
            batched if it has at least batch_size pages and the batch model for this
            batch_size exists already, or if it has at least 32 pages, which builds that model
            (about 10 s and 1.2 GB more memory). Each batch_size used builds a model of its
            own, kept until reset_model().

    Returns:
        List of segmented chemical structure images as numpy arrays.
        If return_bboxes is True, returns a tuple of (segments, bboxes).
        If return_page_numbers is True, returns (segments, page_numbers).
        If both are True, returns (segments, bboxes, page_numbers).
        There is one page number per segment, in the order of the segments: the
        page of the PDF the segment was found on, counted from 1 (every segment of
        an image file is on page 1).

    Raises:
        ValueError: pdf_backend is not one of PDF_BACKENDS, or batch_size is not a positive
            integer.
        ImportError: pdf_backend="pymupdf" for a PDF, and PyMuPDF is not installed.
    """
    _check_pdf_backend(pdf_backend)
    _check_batch_size(batch_size)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    if "poppler_path" in kwargs:
        logger.warning("poppler_path parameter is deprecated and ignored")

    size = _choose_batch_size(lambda: _count_pages(file_path, pdf_backend), batch_size)
    pages = _iter_images_from_file(file_path, pdf_backend)

    all_segments = []
    all_bboxes = []
    all_page_numbers = []
    any_page = False
    # closing(): the threads stop and the PDF is closed at once, also when this loop is left
    # by an error
    with contextlib.closing(_segment_pages(pages, size, expand)) as results:
        for segments, bboxes, page_number in results:
            any_page = True
            all_segments.extend(segments)
            all_bboxes.extend(bboxes)
            all_page_numbers.extend([page_number] * len(segments))

    if not any_page:
        logger.warning(f"No images could be extracted from {file_path}")

    if not (return_bboxes or return_page_numbers):
        return all_segments
    result = (all_segments,)
    if return_bboxes:
        result += (all_bboxes,)
    if return_page_numbers:
        result += (all_page_numbers,)
    return result


def _load_images_from_file(
    file_path: str, pdf_backend: str = DEFAULT_PDF_BACKEND
) -> List[Tuple[np.ndarray, int]]:
    """Load images from PDF or image file.

    Returns:
        List of (image, page_number) tuples. Page numbers are 1-indexed.
    """
    return list(_iter_images_from_file(file_path, pdf_backend))


def _iter_images_from_file(file_path: str, pdf_backend: str = DEFAULT_PDF_BACKEND):
    """(image, page_number) for every page of a PDF, one at a time, or (image, 1) for an image."""
    if file_path.lower().endswith(".pdf"):
        yield from _iter_pdf_pages(file_path, pdf_backend)
    else:
        for image in _load_single_image(file_path):
            yield image, 1


def _count_pages(file_path: str, pdf_backend: str = DEFAULT_PDF_BACKEND) -> int:
    """The number of pages of a PDF (read without rendering), or 1 for an image file."""
    if not file_path.lower().endswith(".pdf"):
        return 1
    open_pdf, _ = _pdf_backend_functions(pdf_backend)
    with _pdf_lock, contextlib.closing(open_pdf(file_path)) as document:
        return len(document)


def _check_pdf_backend(pdf_backend: str) -> None:
    if pdf_backend not in PDF_BACKENDS:
        raise ValueError(
            f"Unknown pdf_backend {pdf_backend!r}: use one of "
            + ", ".join(repr(name) for name in PDF_BACKENDS)
        )


def _import_pymupdf():
    """Import PyMuPDF, which is only needed by the "pymupdf" PDF backend.

    PyMuPDF is an optional dependency (``pip install "decimer-segmentation[pdf]"``)
    because it is licensed under the AGPL, unlike this package. It is imported here,
    when the "pymupdf" backend reads a PDF, and not when this module is imported.
    """
    try:
        import pymupdf
    except ImportError as error:
        raise ImportError(
            'pdf_backend="pymupdf" needs PyMuPDF, an optional dependency of '
            "decimer-segmentation that is not installed (it is licensed under the "
            "AGPL-3.0, so it is not installed by default). Install it with: "
            'pip install "decimer-segmentation[pdf]". '
            "PDFs are read with pypdfium2 by default, which is always installed; "
            "images and numpy arrays need neither."
        ) from error
    return pymupdf


def _open_pdf_pdfium(pdf_path: str):
    """Open a PDF with pypdfium2 (Apache-2.0 / BSD-3-Clause), the default backend."""
    import pypdfium2

    document = pypdfium2.PdfDocument(pdf_path)
    try:
        # Without a form environment (which has to exist before any page is loaded,
        # and is closed with the document) pdfium draws no form fields: a filled-in
        # form would come out blank, where PyMuPDF draws the fields.
        document.init_forms()
    except BaseException:
        document.close()
        raise
    return document


def _render_page_pdfium(document, index: int) -> np.ndarray:
    # pypdfium2 sizes the bitmap as math.ceil(points * scale), and 792 * (300 / 72) is
    # 3300.0000000000005, so a US Letter page would get 3301 rows instead of the 3300
    # that 300 DPI means (and PyMuPDF gives). A scale lower by a part in a billion
    # (0.00003 px on the largest page) gives the exact size and changes nothing else.
    scale = PDF_RENDER_DPI / 72 * (1 - 1e-9)
    with contextlib.closing(document[index]) as page:
        with contextlib.closing(page.render(scale=scale)) as bitmap:
            # White background, no alpha channel, 3 channels in BGR order: what OpenCV
            # and this package use, so no colour conversion. The array is a view of
            # the bitmap's buffer, which goes with the bitmap, hence the copy.
            return bitmap.to_numpy().copy()


def _open_pdf_pymupdf(pdf_path: str):
    """Open a PDF with PyMuPDF (AGPL-3.0), the optional backend."""
    return _import_pymupdf().open(pdf_path)


def _render_page_pymupdf(document, index: int) -> np.ndarray:
    pix = document[index].get_pixmap(dpi=PDF_RENDER_DPI, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _pdf_backend_functions(pdf_backend: str):
    """(open_pdf, render_page) of a PDF backend."""
    _check_pdf_backend(pdf_backend)
    if pdf_backend == "pymupdf":
        return _open_pdf_pymupdf, _render_page_pymupdf
    return _open_pdf_pdfium, _render_page_pdfium


def _iter_pdf_pages(pdf_path: str, pdf_backend: str = DEFAULT_PDF_BACKEND):
    """Render the pages of a PDF one at a time, in page order, at 300 DPI as BGR uint8 arrays.

    Yields (image, page_number) tuples, page numbers counted from 1. Only one page is held at a
    time. Neither PDFium nor PyMuPDF is thread-safe: every call into the library (open, page
    count, render, close) holds _pdf_lock, and the lock is free between pages. The document is
    closed when the pages run out, when rendering fails, and when the caller stops early.
    """
    open_pdf, render_page = _pdf_backend_functions(pdf_backend)
    with _pdf_lock:
        document = open_pdf(pdf_path)
        try:
            pages = len(document)
        except BaseException:
            document.close()
            raise
    try:
        for index in range(pages):
            with _pdf_lock:
                image = render_page(document, index)
            yield image, index + 1
    finally:
        with _pdf_lock:
            document.close()


def _load_pdf_pages(
    pdf_path: str, pdf_backend: str = DEFAULT_PDF_BACKEND
) -> List[Tuple[np.ndarray, int]]:
    """Render all pages of a PDF, in page order, at 300 DPI as BGR uint8 arrays.

    The pages come from _iter_pdf_pages: one open document, rendered one page after the other,
    closed afterwards.

    Returns:
        List of (image, page_number) tuples. Page numbers are 1-indexed.
    """
    return list(_iter_pdf_pages(pdf_path, pdf_backend))


def _load_single_image(image_path: str) -> List[np.ndarray]:
    """Load a single image file."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    return [image]


def segment_chemical_structures(
    image: np.ndarray,
    expand: bool = True,
    visualization: bool = False,
    return_bboxes: bool = False,
) -> Union[List[np.ndarray], Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]]:
    """
    Segment chemical structures from an image.

    Args:
        image: Input image as numpy array (BGR format)
        expand: Whether to expand masks to capture complete structures
        visualization: Whether to display visualization (Jupyter only)
        return_bboxes: Whether to return bounding boxes along with segments

    Returns:
        List of segmented structure images, optionally with bounding boxes.
        If return_bboxes is True, returns a tuple of (segments, bboxes).
    """
    image = _prepare_image(image)
    if image is None:
        return ([], []) if return_bboxes else []

    # Box-sized masks all the way: no (H, W, N) array unless it is drawn
    result = get_model().detect_boxes([image])[0]
    items = _page_items(image, result, expand)

    if visualization and len(items) > 0:
        _visualize_results(image, _items_to_masks(items, image.shape), _items_to_bboxes(items))

    segments, bboxes = _segments_from_items(image, items)
    return (segments, bboxes) if return_bboxes else segments


def _prepare_image(image: np.ndarray) -> Optional[np.ndarray]:
    """The image in BGR order (from gray or BGRA as well), or None for an empty image."""
    if image is None or image.size == 0:
        return None
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _segment_pages(pages, size: int, expand: bool):
    """(segments, bboxes, page_number) for each (image, page_number) of `pages`, in order.

    With size 1, each page is a model call of its own (the batch-1 model). With a larger size,
    `size` pages go through the batch model per call; the last group is filled up with copies
    of its last page, whose results are dropped.

    The three stages overlap: a thread renders the next pages (at most `size` ahead), the
    calling thread runs the model (only this thread calls TensorFlow), and a second thread
    post-processes the previous group. Results keep page order. An error in any stage is raised
    here, after both threads have stopped and `pages` has been closed.
    """
    stop = threading.Event()
    rendered = queue.Queue(maxsize=size)
    renderer = threading.Thread(
        target=_render_pages, args=(pages, rendered, stop), name="decimer-render", daemon=True
    )
    postprocessor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decimer-post")
    pending = collections.deque()
    renderer.start()
    try:
        for group in _groups(rendered, size):
            results = _detect_group(group, size)
            pending.append(postprocessor.submit(_postprocess_group, group, results, expand))
            if len(pending) > 1:  # post-processing runs one group behind the model
                yield from pending.popleft().result()
        if pending:
            yield from pending.popleft().result()
    finally:
        stop.set()
        postprocessor.shutdown(wait=True, cancel_futures=True)
        renderer.join()


_END = object()  # the last item of the render queue (or the exception that ended rendering)


def _put_unless_stopped(target: queue.Queue, item, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            target.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def _render_pages(pages, rendered: queue.Queue, stop: threading.Event) -> None:
    """Render thread: move (image, page_number) items from `pages` into `rendered`, then _END,
    or the first exception (of rendering, or of closing `pages`) in its place."""
    final = _END
    try:
        for image, page_number in pages:
            if not _put_unless_stopped(rendered, (_prepare_image(image), page_number), stop):
                break
    except BaseException as error:  # noqa: B036 - handed to the calling thread
        final = error
    try:
        close = getattr(pages, "close", None)
        if close is not None:
            close()  # a PDF document is closed here, in the thread that read it
    except BaseException as error:  # noqa: B036 - handed to the calling thread
        if final is _END:
            final = error
    _put_unless_stopped(rendered, final, stop)  # the caller waits for this item


def _groups(rendered: queue.Queue, size: int):
    """Groups of up to `size` rendered pages, in order; raises what the render thread raised."""
    group = []
    while True:
        item = rendered.get()
        if item is _END:
            break
        if isinstance(item, BaseException):
            raise item
        group.append(item)
        if len(group) == size:
            yield group
            group = []
    if group:
        yield group


def _detect_group(group, size: int) -> list:
    """The model's detect_boxes() results for the non-empty images of `group` (calling thread)."""
    images = [image for image, _ in group if image is not None]
    if not images:
        return []
    model = get_model() if size == 1 else _get_batch_model(size)
    padded = images + [images[-1]] * (size - len(images))
    return model.detect_boxes(padded)[: len(images)]


def _postprocess_group(group, results: list, expand: bool) -> list:
    """(segments, bboxes, page_number) for every page of `group`, from the model's results."""
    results = iter(results)
    output = []
    for image, page_number in group:
        if image is None:
            output.append(([], [], page_number))
        else:
            output.append((*_postprocess_page(image, next(results), expand), page_number))
    return output


# The box, and the segment, that 1.7.0 gave for a mask without any pixel.
_EMPTY_BOX = (0, 0, 0, 0)


def _empty_segment():
    return np.zeros((1, 1, 4), dtype=np.uint8), _EMPTY_BOX


def _page_items(image: np.ndarray, result: dict, expand: bool) -> list:
    """The masks of one page as (tight box, crop) items (None: a mask without pixels).

    `result` is a MaskRCNN.detect_boxes() result. With expand, the masks are expanded and
    de-duplicated (as get_expanded_masks does); without, they are the model's masks in its order.
    """
    rois = result["rois"]
    items = [_tight((y1, x1), mask) for (y1, x1, _, _), mask in zip(rois, result["box_masks"])]
    if expand and items:
        return _expand_items(image, items, _determine_depiction_size_with_buffer(rois.tolist()))
    return items


def _cutout(image: np.ndarray, box, crop: np.ndarray) -> np.ndarray:
    """The BGRA segment of `image` at `box`: white (and opaque) where `crop` is False."""
    y0, x0, y1, x1 = box
    rgba = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
    rgba[~crop] = 255
    return rgba


def _items_to_bboxes(items: list) -> list:
    return [_EMPTY_BOX if item is None else item[0] for item in items]


def _segments_from_items(image: np.ndarray, items: list):
    """Segments and boxes of the items, in reading order, as segment_chemical_structures returns them."""
    segments, bboxes = [], []
    for item in items:
        if item is None:
            segment, box = _empty_segment()
        else:
            box, crop = item
            segment = _cutout(image, box, crop)
        segments.append(segment)
        bboxes.append(box)

    # Sort in reading order and filter empty
    if segments:
        segments, bboxes = _sort_segments_bboxes(segments, bboxes)
        filtered = [
            (s, b)
            for s, b in zip(segments, bboxes)
            if s is not None and s.size > 0 and s.shape[0] > 0 and s.shape[1] > 0
        ]
        if filtered:
            segments, bboxes = zip(*filtered)
            segments, bboxes = list(segments), list(bboxes)
        else:
            segments, bboxes = [], []
    return segments, bboxes


def _postprocess_page(image: np.ndarray, result: dict, expand: bool):
    """(segments, bboxes) of one page from its MaskRCNN.detect_boxes() result."""
    return _segments_from_items(image, _page_items(image, result, expand))


def _visualize_results(
    image: np.ndarray, masks: np.ndarray, bboxes: List[Tuple[int, int, int, int]]
) -> None:
    """Display visualization of detection results."""
    visualize.display_instances(
        image=image,
        masks=masks,
        class_ids=np.array([0] * len(bboxes)),
        boxes=np.array(bboxes),
        class_names=np.array(["structure"] * len(bboxes)),
    )


def get_mrcnn_results(
    image: np.ndarray,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], List[float]]:
    """
    Run MRCNN detection on an image.

    Returns:
        Tuple of (masks, bounding_boxes, confidence_scores)
    """
    model = get_model()  # downloads and loads the model on the first call
    results = model.detect([image], verbose=0)

    return (
        results[0]["masks"],
        results[0]["rois"].tolist(),
        results[0]["scores"].tolist(),
    )


def get_expanded_masks(image: np.ndarray) -> np.ndarray:
    """
    Get expanded masks that capture complete chemical structures.

    Returns:
        Expanded masks array of shape (height, width, num_masks)
    """
    masks, bboxes, _ = get_mrcnn_results(image)

    if len(bboxes) == 0:
        return masks

    max_size = _determine_depiction_size_with_buffer(bboxes)

    return complete_structure_mask(
        image_array=image, mask_array=masks, max_depiction_size=max_size, debug=False
    )


def determine_depiction_size_with_buffer(
    bboxes: List[Tuple[int, int, int, int]],
) -> Tuple[int, int]:
    """Calculate maximum depiction size with 10% buffer."""
    if not bboxes:
        return (100, 100)

    bboxes_array = np.array(bboxes)
    heights = bboxes_array[:, 2] - bboxes_array[:, 0]
    widths = bboxes_array[:, 3] - bboxes_array[:, 1]

    return (int(1.1 * np.max(heights)), int(1.1 * np.max(widths)))


# Alias for internal use
_determine_depiction_size_with_buffer = determine_depiction_size_with_buffer


def _sort_segments_bboxes(
    segments: List[np.ndarray],
    bboxes: List[Tuple[int, int, int, int]],
    row_threshold: int = 50,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """Sort segments in reading order (top-to-bottom, left-to-right)."""
    if not segments:
        return segments, bboxes

    indices = sorted(range(len(bboxes)), key=lambda i: bboxes[i][0])

    rows = []
    current_row = [indices[0]]

    for i in indices[1:]:
        if abs(bboxes[i][0] - bboxes[current_row[-1]][0]) < row_threshold:
            current_row.append(i)
        else:
            current_row.sort(key=lambda idx: bboxes[idx][1])
            rows.append(current_row)
            current_row = [i]

    current_row.sort(key=lambda idx: bboxes[idx][1])
    rows.append(current_row)

    sorted_indices = [idx for row in rows for idx in row]

    return ([segments[i] for i in sorted_indices], [bboxes[i] for i in sorted_indices])


def apply_masks(
    image: np.ndarray, masks: np.ndarray
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """
    Apply masks to image and extract segmented regions.

    Returns:
        Tuple of (segment_images, bounding_boxes)
    """
    if masks.size == 0 or masks.shape[2] == 0:
        return [], []

    num_masks = masks.shape[2]
    segments = []
    bboxes = []

    for i in range(num_masks):
        segment, bbox = _apply_single_mask(image, masks[:, :, i])
        segments.append(segment)
        bboxes.append(bbox)

    return segments, bboxes


def _apply_single_mask(
    image: np.ndarray, mask: np.ndarray
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Apply a single mask to extract a segment from the image."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        return np.zeros((1, 1, 4), dtype=np.uint8), (0, 0, 0, 0)

    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]

    y0, y1 = y_indices[0], y_indices[-1] + 1
    x0, x1 = x_indices[0], x_indices[-1] + 1

    roi = image[y0:y1, x0:x1].copy()
    mask_roi = mask[y0:y1, x0:x1]

    if len(roi.shape) == 2:
        roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

    alpha = (mask_roi * 255).astype(np.uint8)
    b, g, r = cv2.split(roi)
    rgba = cv2.merge([b, g, r, alpha])
    rgba[alpha == 0] = [255, 255, 255, 255]

    return rgba, (y0, x0, y1, x1)


def save_images(images: List[np.ndarray], output_dir: str, base_name: str) -> None:
    """Save images to disk with generated filenames."""
    os.makedirs(output_dir, exist_ok=True)

    for index, image in enumerate(images):
        if image is None or image.size == 0:
            continue
        filepath = os.path.join(output_dir, f"{base_name}_{index}.png")
        cv2.imwrite(filepath, image)


def get_bnw_image(image: np.ndarray) -> np.ndarray:
    """Convert image to black and white using Otsu thresholding."""
    if image is None or image.size == 0:
        return image

    if len(image.shape) == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image

    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binarized


def get_square_image(image: np.ndarray, target_size: int = 299) -> np.ndarray:
    """Resize image to square without distortion (with padding)."""
    if image is None or image.size == 0:
        return np.full((target_size, target_size), 255, dtype=np.uint8)

    if len(image.shape) == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image

    h, w = gray.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    output = np.full((target_size, target_size), 255, dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    output[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return output


# =============================================================================
# Configuration API
# =============================================================================


def set_inference_config(
    post_nms_rois: Optional[int] = None,
    detection_max_instances: Optional[int] = None,
    detection_min_confidence: Optional[float] = None,
) -> None:
    """
    Configure inference parameters for speed/accuracy tradeoff.
    Must be called BEFORE first model load (call reset_model() first if a model is loaded).

    A setting that is not given keeps its current value.

    Args:
        post_nms_rois: ROIs after NMS (default: 500, original: 1000). It also sets the pre-NMS
            limit to six times this number (the default limit is 6000, so passing 500 gives a
            limit of 3000).
        detection_max_instances: Max detections per page (default: 100)
        detection_min_confidence: Min confidence (default: 0.75). The model has two classes
            (background and chemical structure) and keeps a box only if structure is the more
            likely one, so every score is at least 0.5: a value below 0.5 changes nothing.
    """
    # Under _model_lock, which a loading model holds: no model copies half-changed settings.
    with _model_lock:
        if _model is not None or _batch_models:
            logger.warning(
                "Config changes won't take effect - model already loaded. "
                "Call reset_model() first."
            )
            return

        if post_nms_rois is not None:
            _inference_config.POST_NMS_ROIS_INFERENCE = post_nms_rois
            _inference_config.PRE_NMS_LIMIT = post_nms_rois * 6
        if detection_max_instances is not None:
            _inference_config.DETECTION_MAX_INSTANCES = detection_max_instances
        if detection_min_confidence is not None:
            _inference_config.DETECTION_MIN_CONFIDENCE = detection_min_confidence


def reset_model() -> None:
    """Reset model to allow reconfiguration.

    The loaded models are dropped; the next call loads them with the current settings. The
    settings themselves stay as set_inference_config() left them (no defaults are restored).
    """
    global _model, _model_warmed_up

    with _model_lock:
        _model = None
        _model_warmed_up = False
        _batch_models.clear()

    logger.info("Model reset. New config will apply on next load.")


# =============================================================================
# CLI
# =============================================================================


def main():
    """Command-line interface for DECIMER Segmentation."""
    logging.basicConfig(level=logging.INFO)  # the command line shows its progress

    parser = argparse.ArgumentParser(
        description="Segment chemical structures from scientific literature"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input file path (PDF or image)"
    )
    parser.add_argument("--output", "-o", help="Output directory")
    parser.add_argument(
        "--no-expand", action="store_true", help="Disable mask expansion"
    )
    parser.add_argument(
        "--fast", action="store_true", help="Use faster settings (fewer proposals)"
    )
    parser.add_argument(
        "--pdf-backend",
        "--pdf_backend",
        dest="pdf_backend",
        choices=PDF_BACKENDS,
        default=DEFAULT_PDF_BACKEND,
        help="Library that renders PDF pages (default: %(default)s; pymupdf is "
        "AGPL-3.0 and needs: pip install 'decimer-segmentation[pdf]')",
    )

    args = parser.parse_args()

    if args.fast:
        # 0.7 is what --fast has always used (it was set_inference_config()'s default).
        set_inference_config(
            post_nms_rois=300, detection_max_instances=30, detection_min_confidence=0.7
        )

    output_dir = args.output or f"{args.input}_output"
    segment_dir = os.path.join(output_dir, "segments")

    # The model is loaded by the file function: one page at a time, or a batch model for a long
    # file on Keras 3. Loading the one-page model here first would build both for a long file.
    logger.info(f"Processing: {args.input}")
    segments = segment_chemical_structures_from_file(
        args.input, expand=not args.no_expand, pdf_backend=args.pdf_backend
    )

    if not segments:
        logger.warning("No chemical structures found.")
        return

    base_name = os.path.splitext(os.path.basename(args.input))[0]
    save_images(segments, segment_dir, base_name)
    logger.info(f"Saved {len(segments)} segments to {segment_dir}")


if __name__ == "__main__":
    main()
