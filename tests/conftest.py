"""
Pytest Configuration and Fixtures

Shared fixtures for DECIMER Segmentation tests.
"""

import os
import sys
import warnings
import pytest
import numpy as np
import pystow
import tempfile

# Suppress SWIG-related deprecation warnings from third-party libraries (e.g., OpenCV)
# These warnings come from importlib._bootstrap and cannot be easily fixed
warnings.filterwarnings(
    "ignore",
    message=r"builtin type Swig.*",
    category=DeprecationWarning,
    module="importlib._bootstrap",
)
warnings.filterwarnings(
    "ignore",
    message=r"builtin type swigvarlink.*",
    category=DeprecationWarning,
    module="importlib._bootstrap",
)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_image():
    """Generate a sample test image."""
    image = np.ones((500, 500, 3), dtype=np.uint8) * 255
    return image


@pytest.fixture
def sample_image_with_structures():
    """Generate a sample image with structure-like shapes."""
    import cv2

    image = np.ones((500, 500, 3), dtype=np.uint8) * 255

    # Add some black shapes
    cv2.rectangle(image, (50, 50), (150, 150), (0, 0, 0), 2)
    cv2.circle(image, (300, 100), 40, (0, 0, 0), 2)
    cv2.line(image, (100, 100), (120, 120), (0, 0, 0), 2)

    # Add filled structure in bottom
    cv2.rectangle(image, (200, 300), (350, 450), (0, 0, 0), -1)

    return image


@pytest.fixture
def sample_mask():
    """Generate a sample binary mask."""
    mask = np.zeros((500, 500), dtype=bool)
    mask[100:200, 100:200] = True
    return mask


@pytest.fixture
def sample_masks():
    """Generate multiple sample masks."""
    masks = np.zeros((500, 500, 3), dtype=bool)
    masks[50:100, 50:100, 0] = True
    masks[200:300, 200:300, 1] = True
    masks[350:450, 100:200, 2] = True
    return masks


@pytest.fixture
def temp_output_dir():
    """Create a temporary output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def temp_image_file(sample_image):
    """Create a temporary image file."""
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, sample_image)
        yield f.name
        os.unlink(f.name)


@pytest.fixture
def inference_settings():
    """The package's inference settings (decimer_segmentation._inference_config), put back after
    the test; no model is kept before or after it."""
    from decimer_segmentation import decimer_segmentation as ds

    names = (
        "POST_NMS_ROIS_INFERENCE", "DETECTION_MAX_INSTANCES",
        "DETECTION_MIN_CONFIDENCE", "PRE_NMS_LIMIT",
    )
    ds.reset_model()
    saved = {name: getattr(ds._inference_config, name) for name in names}
    yield ds._inference_config
    for name, value in saved.items():
        setattr(ds._inference_config, name, value)
    ds.reset_model()


@pytest.fixture
def mock_model_detection(monkeypatch):
    """
    Mock the model detection to return fake results without running the actual model.
    Returns 2 fake detections per image for testing.
    """

    def mock_get_mrcnn_results(image):
        """Return fake detection results."""
        h, w = image.shape[:2]
        # Create 2 fake masks
        masks = np.zeros((h, w, 2), dtype=bool)
        masks[50:150, 50:150, 0] = True
        masks[200:300, 200:300, 1] = True

        # Fake bounding boxes (y0, x0, y1, x1)
        bboxes = [(50, 50, 150, 150), (200, 200, 300, 300)]

        # Fake confidence scores
        scores = [0.95, 0.92]

        return masks, bboxes, scores

    class MockModel:
        """The same 2 detections as a model; the pipeline asks it for box-sized masks."""

        def detect(self, images, verbose=0):
            masks, bboxes, scores = mock_get_mrcnn_results(images[0])
            return [{"masks": masks, "rois": np.array(bboxes), "scores": np.array(scores)}]

        def detect_boxes(self, images):
            from tests.helpers import boxes_from_detect

            return boxes_from_detect(self.detect(images))

    # Patch the model the pipeline uses
    import decimer_segmentation.decimer_segmentation as ds

    model = MockModel()
    monkeypatch.setattr(ds, "get_model", lambda: model)


@pytest.fixture
def without_pymupdf(monkeypatch):
    """Make `import pymupdf` fail, as it does where PyMuPDF is not installed."""
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)


@pytest.fixture(scope="session")
def model_available():
    """Check if the model weights are available."""
    model_path = os.path.join(
        str(pystow.join("DECIMER-Segmentation_model")), "mask_rcnn_molecule.h5"
    )
    return os.path.exists(model_path)


# Configure pytest markers
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "requires_model: marks tests that require model weights"
    )
    config.addinivalue_line("markers", "benchmark: marks benchmark tests")


# Skip model-dependent tests if model not available
def pytest_collection_modifyitems(config, items):
    """Modify test collection based on available resources."""
    model_path = os.path.join(
        str(pystow.join("DECIMER-Segmentation_model")), "mask_rcnn_molecule.h5"
    )
    model_available = os.path.exists(model_path)

    # CI sets DECIMER_REQUIRE_MODEL=1: there the tests that need the model must run, not skip.
    if not model_available and os.environ.get("DECIMER_REQUIRE_MODEL") == "1":
        raise pytest.UsageError(f"DECIMER_REQUIRE_MODEL=1 but no weights at {model_path}")

    if not model_available:
        skip_model = pytest.mark.skip(reason="Model weights not available")
        for item in items:
            if "requires_model" in item.keywords:
                item.add_marker(skip_model)
