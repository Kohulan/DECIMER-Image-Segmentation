"""Reference data made with decimer-segmentation 1.6.0, and the code that makes and reads it.

    python -m tests.golden write

was run once, on 1.6.0 with TensorFlow 2.15.1 on CPU, to write the files in tests/data:

- test_page_p001.png: page 1 of Validation/test_page.pdf, rendered by the package (pdfium, 300 DPI).
  The tests read this image instead of rendering the PDF, so that a different pypdfium2 cannot
  change what the model sees.
- golden_boxes_1.6.0.json: the boxes that segment_chemical_structures() returned for each page of
  golden_pages(), with and without mask expansion.
- legacy_page.png and legacy_complete_structure_1.6.0.npz: a synthetic page, three input masks, and
  what the old complete_structure.complete_structure_mask() made of them. The page was drawn once
  and saved: OpenCV 4 and 5 draw lines and text differently, so a page drawn while the tests run
  would differ between setups.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
TEST_PAGE_PNG = DATA / "test_page_p001.png"
GOLDEN_JSON = DATA / "golden_boxes_1.6.0.json"
LEGACY_PAGE_PNG = DATA / "legacy_page.png"
LEGACY_NPZ = DATA / "legacy_complete_structure_1.6.0.npz"
LEGACY_MAX_DEPICTION_SIZE = (300, 300)

# Every public name that `import decimer_segmentation` gave in 1.6.0.
NAMES_1_6_0 = [
    "DEFAULT_PDF_BACKEND", "InferenceConfig", "List", "MODEL_DOWNLOAD_URL", "MODEL_FILENAME",
    "Optional", "PDF_BACKENDS", "PDF_RENDER_DPI", "Tuple", "Union", "annotations", "apply_masks",
    "argparse", "binarize_image", "binary_dilation", "binary_erosion", "complete_structure",
    "complete_structure_mask", "contextlib", "cv2", "decimer_segmentation",
    "detect_horizontal_and_vertical_lines", "detect_lines", "determine_depiction_size_with_buffer",
    "download_trained_weights", "expand_masks", "expansion_coordination", "filter_duplicate_masks",
    "find_equidistant_points", "get_bnw_image", "get_expanded_masks", "get_model",
    "get_mrcnn_results", "get_seeds", "get_square_image", "itertools", "label", "logger",
    "logging", "main", "modellib", "moldetect", "mrcnn", "np", "optimized_complete_structure", "os",
    "plot_it", "plt", "pystow", "reset_model", "rgb2gray", "save_images",
    "segment_chemical_structures", "segment_chemical_structures_from_file",
    "set_inference_config", "tf", "threading", "threshold_otsu", "visualize",
]
# The names of those that came from the old module, decimer_segmentation.complete_structure.
OLD_MODULE_NAMES = [
    "binarize_image", "binary_dilation", "binary_erosion", "complete_structure_mask",
    "detect_horizontal_and_vertical_lines", "detect_lines", "expand_masks",
    "expansion_coordination", "filter_duplicate_masks", "find_equidistant_points", "get_seeds",
    "itertools", "label", "plot_it", "plt", "rgb2gray", "threshold_otsu",
]


def caffeine_page() -> np.ndarray:
    """Validation/Abstract1.png (two caffeine structures, transparent) on white, BGR uint8."""
    rgba = cv2.imread(str(REPO_ROOT / "Validation" / "Abstract1.png"), cv2.IMREAD_UNCHANGED)
    alpha = rgba[:, :, 3:] / 255.0
    return np.round(rgba[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)


def assert_boxes_match(actual: list, expected: list, tolerance: int) -> None:
    """The same number of boxes, every box edge within `tolerance` pixels of the expected one."""
    assert len(actual) == len(expected)
    if expected:
        difference = np.abs(np.array(actual) - np.array(expected)).max()
        assert difference <= tolerance, f"{actual} != {expected}"


def golden_pages() -> dict:
    """The pages of the golden prediction test, BGR uint8."""
    return {
        "test_page_p001": cv2.imread(str(TEST_PAGE_PNG), cv2.IMREAD_COLOR),
        "caffeine": caffeine_page(),
        "blank": np.full((3508, 2480, 3), 255, np.uint8),
    }


def predict_boxes(image: np.ndarray) -> dict:
    """The boxes (y0, x0, y1, x1) of segment_chemical_structures(), with and without expansion."""
    from decimer_segmentation import segment_chemical_structures

    boxes = {}
    for mode, expand in (("expand", True), ("noexpand", False)):
        _, bboxes = segment_chemical_structures(image, expand=expand, return_bboxes=True)
        boxes[mode] = [[int(value) for value in box] for box in bboxes]
    return boxes


def _pack(masks: np.ndarray) -> dict:
    return {"bits": np.packbits(masks.astype(bool), axis=None), "shape": np.array(masks.shape)}


def _unpack(bits: np.ndarray, shape: np.ndarray) -> np.ndarray:
    count = int(np.prod(shape))
    return np.unpackbits(bits)[:count].reshape(tuple(shape)).astype(bool)


def legacy_case():
    """The saved synthetic page (BGR), its three input masks, and max_depiction_size."""
    image = cv2.imread(str(LEGACY_PAGE_PNG), cv2.IMREAD_COLOR)
    data = np.load(LEGACY_NPZ)
    masks = _unpack(data["masks_bits"], data["masks_shape"])
    return image, masks, LEGACY_MAX_DEPICTION_SIZE


def legacy_expected() -> np.ndarray:
    """What 1.6.0's complete_structure.complete_structure_mask() returned for legacy_case()."""
    data = np.load(LEGACY_NPZ)
    return _unpack(data["expected_bits"], data["expected_shape"])


def _draw_legacy_case():
    image = np.full((1200, 1600, 3), 255, np.uint8)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]
    ring = np.array([[400 + 80 * np.cos(a), 400 + 80 * np.sin(a)] for a in angles], np.int32)
    cv2.polylines(image, [ring], True, (0, 0, 0), 4)
    cv2.putText(image, "OH", (500, 330), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    cv2.line(image, (50, 800), (1550, 800), (0, 0, 0), 3)  # a table rule
    cv2.line(image, (900, 100), (1400, 600), (0, 0, 0), 3)  # a long diagonal line
    masks = np.zeros((1200, 1600, 3), bool)
    masks[330:420, 330:420, 0] = True  # part of the ring
    masks[760:840, 600:700, 1] = True  # across the rule
    masks[270:340, 490:580, 2] = True  # on the label
    return image, masks


def write() -> None:
    """Write the reference files with the installed decimer_segmentation (run on 1.6.0)."""
    import tensorflow as tf

    import decimer_segmentation
    from decimer_segmentation import complete_structure
    from decimer_segmentation import decimer_segmentation as ds

    DATA.mkdir(exist_ok=True)
    if not TEST_PAGE_PNG.exists():
        page, _ = ds._load_pdf_pages(str(REPO_ROOT / "Validation" / "test_page.pdf"), "pdfium")[0]
        cv2.imwrite(str(TEST_PAGE_PNG), page)

    golden = {
        "made_with": {
            "decimer_segmentation": decimer_segmentation.__version__,
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "pages": {name: predict_boxes(image) for name, image in golden_pages().items()},
    }
    GOLDEN_JSON.write_text(json.dumps(golden, indent=1) + "\n")

    image, masks = _draw_legacy_case()
    cv2.imwrite(str(LEGACY_PAGE_PNG), image)
    image = cv2.imread(str(LEGACY_PAGE_PNG), cv2.IMREAD_COLOR)  # exactly what the test reads
    expected = complete_structure.complete_structure_mask(image, masks, LEGACY_MAX_DEPICTION_SIZE)
    packed_masks, packed_expected = _pack(masks), _pack(expected)
    np.savez_compressed(
        LEGACY_NPZ,
        masks_bits=packed_masks["bits"],
        masks_shape=packed_masks["shape"],
        expected_bits=packed_expected["bits"],
        expected_shape=packed_expected["shape"],
    )
    print(json.dumps(golden["made_with"]))
    for name, boxes in golden["pages"].items():
        print(f"{name}: {len(boxes['expand'])} expanded, {len(boxes['noexpand'])} not expanded")
    print(f"legacy: expected masks {expected.shape}, {int(expected.sum())} pixels")


if __name__ == "__main__":
    if sys.argv[1:] != ["write"]:
        raise SystemExit("usage: python -m tests.golden write")
    write()
