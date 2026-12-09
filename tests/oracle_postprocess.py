"""The 1.7.0 post-processing, copied word for word from commit 72c1111, as the oracle for the speed work.

The fast code must give byte-identical results to these functions. Do not edit them: they are the
reference. (Generated from `git show 72c1111:<file>`; only the method `unmold_detections` was moved to
module level, and `oracle_segment` composes the functions as segment_chemical_structures did.)
"""

from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import cv2
import numpy as np


# ---- decimer_segmentation/mrcnn/utils.py ----


def resize(
    image: np.ndarray,
    output_shape: Tuple[int, int],
    order: int = 1,
    mode: str = "constant",
    cval: float = 0,
    clip: bool = True,
    preserve_range: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Resize image using OpenCV (faster than skimage).
    """
    # Map order to interpolation method
    if order == 0:
        interpolation = cv2.INTER_NEAREST
    elif order == 1:
        interpolation = cv2.INTER_LINEAR
    elif order == 3:
        interpolation = cv2.INTER_CUBIC
    else:
        interpolation = cv2.INTER_LANCZOS4

    # Handle output shape (OpenCV uses width, height)
    output_size = (output_shape[1], output_shape[0])

    resized = cv2.resize(image, output_size, interpolation=interpolation)

    if clip:
        if image.dtype == bool:
            resized = resized > 0.5
        elif np.issubdtype(image.dtype, np.integer):
            info = np.iinfo(image.dtype)
            resized = np.clip(resized, info.min, info.max)

    return resized


def unmold_mask(
    mask: np.ndarray, bbox: np.ndarray, image_shape: Tuple[int, int, int]
) -> np.ndarray:
    """
    Convert neural network mask to full size.
    """
    threshold = 0.5
    y1, x1, y2, x2 = bbox

    mask = resize(mask, (y2 - y1, x2 - x1))
    mask = (mask >= threshold).astype(bool)

    full_mask = np.zeros(image_shape[:2], dtype=bool)
    full_mask[y1:y2, x1:x2] = mask

    return full_mask


def norm_boxes(boxes: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert boxes from pixel to normalized coordinates.
    """
    h, w = shape
    scale = np.array([h - 1, w - 1, h - 1, w - 1])
    shift = np.array([0, 0, 1, 1])
    return ((boxes - shift) / scale).astype(np.float32)


def denorm_boxes(boxes: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert boxes from normalized to pixel coordinates.
    """
    h, w = shape
    scale = np.array([h - 1, w - 1, h - 1, w - 1])
    shift = np.array([0, 0, 1, 1])
    return np.around(boxes * scale + shift).astype(np.int32)


# ---- decimer_segmentation/mrcnn/model.py (MaskRCNN.unmold_detections) ----


def unmold_detections(
    self, detections, mrcnn_mask, original_image_shape, image_shape, window
):
    """Convert detections to final format."""
    zero_ix = np.where(detections[:, 4] == 0)[0]
    N = zero_ix[0] if zero_ix.shape[0] > 0 else detections.shape[0]

    boxes = detections[:N, :4]
    class_ids = detections[:N, 4].astype(np.int32)
    scores = detections[:N, 5]
    masks = mrcnn_mask[np.arange(N), :, :, class_ids]

    window = norm_boxes(window, image_shape[:2])
    wy1, wx1, wy2, wx2 = window
    shift = np.array([wy1, wx1, wy1, wx1])
    wh, ww = wy2 - wy1, wx2 - wx1
    scale = np.array([wh, ww, wh, ww])

    boxes = np.divide(boxes - shift, scale)
    boxes = denorm_boxes(boxes, original_image_shape[:2])

    exclude_ix = np.where(
        (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) <= 0
    )[0]

    if exclude_ix.shape[0] > 0:
        boxes = np.delete(boxes, exclude_ix, axis=0)
        class_ids = np.delete(class_ids, exclude_ix, axis=0)
        scores = np.delete(scores, exclude_ix, axis=0)
        masks = np.delete(masks, exclude_ix, axis=0)
        N = class_ids.shape[0]

    full_masks = []
    for i in range(N):
        full_mask = unmold_mask(masks[i], boxes[i], original_image_shape)
        full_masks.append(full_mask)

    full_masks = (
        np.stack(full_masks, axis=-1)
        if full_masks
        else np.empty(original_image_shape[:2] + (0,))
    )

    return boxes, class_ids, scores, full_masks


# ---- decimer_segmentation/optimized_complete_structure.py ----


def complete_structure_mask(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    max_depiction_size: Tuple[int, int],
    debug: bool = False,
) -> np.ndarray:
    """
    Expand masks to capture complete chemical structures.

    This function takes initial detection masks and expands them to include
    any parts of the chemical structure that may have been missed, while
    avoiding inclusion of tables, lines, or other non-structure elements.

    Args:
        image_array: Input image as numpy array (BGR format)
        mask_array: Initial masks from MRCNN, shape (height, width, num_masks)
        max_depiction_size: Tuple of (max_height, max_width) for structure sizing
        debug: If True, display intermediate results (requires matplotlib)

    Returns:
        Expanded masks array of shape (height, width, num_masks)
    """
    if mask_array.size == 0 or mask_array.shape[2] == 0:
        return mask_array

    # Step 1: Binarize the image
    binarized = _binarize_image_fast(image_array, threshold=0.72)

    if debug:
        _debug_plot(binarized, "Binarized Image")

    # Step 2: Apply erosion to clean up the image
    blur_factor = max(2, image_array.shape[1] // 185)
    kernel = np.ones((blur_factor, blur_factor), dtype=np.uint8)

    # Use OpenCV for faster morphological operations
    eroded = cv2.erode(binarized.astype(np.uint8) * 255, kernel, iterations=1) > 127

    if debug:
        _debug_plot(eroded, "Eroded Image")

    # Step 3: Detect exclusion regions (lines, tables, etc.)
    exclusion_mask = _create_exclusion_mask(
        binarized=binarized,
        eroded=eroded,
        mask_array=mask_array,
        max_depiction_size=max_depiction_size,
        kernel=kernel,
        debug=debug,
    )

    # Step 4: Create the working image with exclusions applied
    working_image = eroded.copy()
    working_image[exclusion_mask] = True  # Set exclusion regions to white (background)

    if debug:
        _debug_plot(working_image, "Working Image with Exclusions")

    # Step 5: Expand each mask
    num_masks = mask_array.shape[2]

    if num_masks <= 3:
        # Sequential processing for small numbers
        expanded_masks = [
            _expand_single_mask(mask_array[:, :, i], working_image, exclusion_mask)
            for i in range(num_masks)
        ]
    else:
        # Parallel processing for larger numbers
        expanded_masks = _expand_masks_parallel(
            mask_array, working_image, exclusion_mask
        )

    # Step 6: Filter duplicates efficiently
    unique_masks = _filter_duplicate_masks(expanded_masks)

    if not unique_masks:
        return np.empty((image_array.shape[0], image_array.shape[1], 0), dtype=bool)

    return np.stack(unique_masks, axis=-1)


def _binarize_image_fast(image: np.ndarray, threshold: float = 0.72) -> np.ndarray:
    """
    Fast image binarization using OpenCV.

    Args:
        image: Input BGR image
        threshold: Binarization threshold (0-1)

    Returns:
        Binary image (True = white/background, False = dark/foreground)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Normalize to 0-1 range
    normalized = gray.astype(np.float32) / 255.0

    return normalized > threshold


def _create_exclusion_mask(
    binarized: np.ndarray,
    eroded: np.ndarray,
    mask_array: np.ndarray,
    max_depiction_size: Tuple[int, int],
    kernel: np.ndarray,
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask of regions to exclude from expansion (lines, tables, etc.).

    Args:
        binarized: Binarized image
        eroded: Eroded image
        mask_array: Original detection masks
        max_depiction_size: Max structure size for line detection thresholds
        kernel: Morphological kernel
        debug: Whether to display debug plots

    Returns:
        Boolean mask where True indicates exclusion regions
    """
    # Detect horizontal and vertical lines
    hv_lines = _detect_horizontal_vertical_lines(eroded, max_depiction_size)

    if debug:
        _debug_plot(hv_lines, "Horizontal/Vertical Lines")

    # Detect arbitrary lines using Hough transform
    segmentation_mask = np.any(mask_array, axis=2)
    hough_lines = _detect_hough_lines(binarized, max_depiction_size, segmentation_mask)

    # Dilate Hough lines to create buffer zone
    if hough_lines.any():
        hough_lines = (
            cv2.dilate(hough_lines.astype(np.uint8) * 255, kernel, iterations=1) > 127
        )

    if debug:
        _debug_plot(hough_lines, "Hough Lines (dilated)")

    # Combine exclusion masks
    exclusion_mask = hv_lines | hough_lines

    if debug:
        _debug_plot(exclusion_mask, "Combined Exclusion Mask")

    return exclusion_mask


def _detect_horizontal_vertical_lines(
    image: np.ndarray, max_depiction_size: Tuple[int, int]
) -> np.ndarray:
    """
    Detect long horizontal and vertical lines (table borders, separators).

    Args:
        image: Binarized/eroded image (True = white)
        max_depiction_size: (height, width) for line length thresholds

    Returns:
        Boolean mask of detected lines
    """
    # Convert to uint8 for OpenCV (invert so lines are white)
    img_uint8 = (~image).astype(np.uint8) * 255

    structure_height, structure_width = max_depiction_size

    # Detect horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (structure_width, 1))
    horizontal_mask = cv2.morphologyEx(
        img_uint8, cv2.MORPH_OPEN, horizontal_kernel, iterations=2
    )

    # Detect vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, structure_height))
    vertical_mask = cv2.morphologyEx(
        img_uint8, cv2.MORPH_OPEN, vertical_kernel, iterations=2
    )

    # Combine and return as boolean
    return (horizontal_mask > 127) | (vertical_mask > 127)


def _detect_hough_lines(
    binarized: np.ndarray,
    max_depiction_size: Tuple[int, int],
    segmentation_mask: np.ndarray,
) -> np.ndarray:
    """
    Detect arbitrary lines using probabilistic Hough transform.

    Args:
        binarized: Binarized image
        max_depiction_size: For minimum line length threshold
        segmentation_mask: Mask indicating detected structure regions

    Returns:
        Boolean mask of detected lines
    """
    # Convert to uint8 (invert so lines are white)
    img_uint8 = (~binarized).astype(np.uint8) * 255

    # Detect lines
    min_line_length = max(max_depiction_size) // 4
    lines = cv2.HoughLinesP(
        img_uint8,
        rho=1,
        theta=np.pi / 180,
        threshold=10,  # Slightly higher threshold to reduce noise
        minLineLength=min_line_length,
        maxLineGap=10,
    )

    if lines is None:
        return np.zeros_like(binarized, dtype=bool)

    # Create exclusion mask
    exclusion = np.zeros_like(img_uint8, dtype=np.uint8)

    # OpenCV 4 returns the lines as (N, 1, 4), OpenCV 5 as (N, 4)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):

        # Check if line passes through structure regions
        if _line_intersects_structure(x1, y1, x2, y2, segmentation_mask):
            continue

        # Draw line on exclusion mask
        cv2.line(exclusion, (x1, y1), (x2, y2), 255, 2)

    return exclusion > 127


def _line_intersects_structure(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    segmentation_mask: np.ndarray,
    num_samples: int = 7,
) -> bool:
    """
    Check if a line intersects with structure regions.

    Args:
        x1, y1: Start point
        x2, y2: End point
        segmentation_mask: Mask of structure regions
        num_samples: Number of points to sample along line

    Returns:
        True if line intersects structure regions
    """
    h, w = segmentation_mask.shape

    # Sample points along the line (excluding endpoints)
    for i in range(1, num_samples - 1):
        t = i / (num_samples - 1)
        x = int(x1 + t * (x2 - x1))
        y = int(y1 + t * (y2 - y1))

        # Bounds check
        if 0 <= x < w and 0 <= y < h:
            if segmentation_mask[y, x]:
                return True

    return False


def _expand_single_mask(
    mask: np.ndarray, working_image: np.ndarray, exclusion_mask: np.ndarray
) -> np.ndarray:
    """
    Expand a single mask to capture complete structure.

    Args:
        mask: Binary mask for a single structure
        working_image: Processed image (True = background)
        exclusion_mask: Regions to exclude from expansion

    Returns:
        Expanded binary mask
    """
    # Find seed pixels within the mask
    seeds = _get_seed_pixels(mask, working_image, exclusion_mask)

    if not seeds:
        return mask

    # Use connected components to expand from seeds
    return _flood_fill_from_seeds(working_image, seeds)


def _get_seed_pixels(
    mask: np.ndarray, image: np.ndarray, exclusion_mask: np.ndarray
) -> List[Tuple[int, int]]:
    """
    Find seed pixels for flood fill expansion.

    Seeds are pixels that are:
    - Within the inner 80% of the mask
    - On dark (foreground) pixels in the image
    - Not in exclusion regions

    Args:
        mask: Binary mask
        image: Working image (True = background)
        exclusion_mask: Exclusion regions

    Returns:
        List of (x, y) seed coordinates
    """
    # Find mask bounds
    mask_coords = np.where(mask)
    if len(mask_coords[0]) == 0:
        return []

    y_min, y_max = mask_coords[0].min(), mask_coords[0].max()
    x_min, x_max = mask_coords[1].min(), mask_coords[1].max()

    # Calculate inner 80% bounds
    y_margin = (y_max - y_min) * 0.1
    x_margin = (x_max - x_min) * 0.1

    inner_y_min = int(y_min + y_margin)
    inner_y_max = int(y_max - y_margin)
    inner_x_min = int(x_min + x_margin)
    inner_x_max = int(x_max - x_margin)

    # Find valid seed pixels using vectorized operations
    # Create a combined mask for valid seed regions
    valid_region = np.zeros_like(mask, dtype=bool)
    valid_region[inner_y_min : inner_y_max + 1, inner_x_min : inner_x_max + 1] = True

    # Combine conditions: in mask, in valid region, on dark pixel, not excluded
    seed_mask = (
        mask & valid_region & (~image) & (~exclusion_mask)  # Dark pixels (foreground)
    )

    # Extract coordinates
    seed_coords = np.where(seed_mask)

    # Convert to list of (x, y) tuples
    # Limit to reasonable number of seeds for performance
    max_seeds = 1000
    step = max(1, len(seed_coords[0]) // max_seeds)

    seeds = [
        (seed_coords[1][i], seed_coords[0][i])
        for i in range(0, len(seed_coords[0]), step)
    ]

    return seeds


def _flood_fill_from_seeds(
    image: np.ndarray, seeds: List[Tuple[int, int]]
) -> np.ndarray:
    """
    Perform flood fill from seed pixels using connected components.

    Args:
        image: Working image (True = background)
        seeds: List of (x, y) seed coordinates

    Returns:
        Expanded binary mask
    """
    # Create inverted image for connected components (foreground = 255)
    foreground = (~image).astype(np.uint8)

    # Find connected components
    num_labels, labels = cv2.connectedComponents(foreground, connectivity=8)

    # Find labels at seed positions
    seed_labels = set()
    for x, y in seeds:
        if 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]:
            label = labels[y, x]
            if label > 0:  # Ignore background (label 0)
                seed_labels.add(label)

    # Create expanded mask from seed labels
    expanded_mask = np.zeros_like(image, dtype=bool)
    for label in seed_labels:
        expanded_mask |= labels == label

    return expanded_mask


def _expand_masks_parallel(
    mask_array: np.ndarray, working_image: np.ndarray, exclusion_mask: np.ndarray
) -> List[np.ndarray]:
    """
    Expand multiple masks in parallel.

    Args:
        mask_array: Array of masks, shape (h, w, num_masks)
        working_image: Processed image
        exclusion_mask: Exclusion regions

    Returns:
        List of expanded masks
    """
    num_masks = mask_array.shape[2]

    def expand_mask_wrapper(i: int) -> Tuple[int, np.ndarray]:
        expanded = _expand_single_mask(
            mask_array[:, :, i], working_image, exclusion_mask
        )
        return i, expanded

    expanded_masks = [None] * num_masks

    with ThreadPoolExecutor(max_workers=min(4, num_masks)) as executor:
        futures = [executor.submit(expand_mask_wrapper, i) for i in range(num_masks)]
        for future in futures:
            i, expanded = future.result()
            expanded_masks[i] = expanded

    return expanded_masks


def _filter_duplicate_masks(masks: List[np.ndarray]) -> List[np.ndarray]:
    """
    Remove duplicate masks efficiently.

    Uses a hash-based approach with collision detection for accuracy.

    Args:
        masks: List of binary masks

    Returns:
        List of unique masks
    """
    if not masks:
        return []

    unique_masks = []
    seen_hashes = {}

    for mask in masks:
        if mask is None or mask.size == 0:
            continue

        # Compute hash
        mask_bytes = mask.tobytes()
        mask_hash = hash(mask_bytes)

        # Check for collision
        if mask_hash in seen_hashes:
            # Verify it's actually a duplicate (handle hash collisions)
            is_duplicate = False
            for existing_mask in seen_hashes[mask_hash]:
                if np.array_equal(mask, existing_mask):
                    is_duplicate = True
                    break

            if not is_duplicate:
                seen_hashes[mask_hash].append(mask)
                unique_masks.append(mask)
        else:
            seen_hashes[mask_hash] = [mask]
            unique_masks.append(mask)

    return unique_masks


def _debug_plot(image: np.ndarray, title: str = "") -> None:
    """
    Display an image for debugging purposes.

    Args:
        image: Image to display
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 8))
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
        plt.show()
    except ImportError:
        pass


def binarize_image(image_array: np.ndarray, threshold="otsu") -> np.ndarray:
    """Backward compatible binarize function."""
    if threshold == "otsu":
        threshold = 0.72  # Approximate Otsu for typical document images
    return _binarize_image_fast(image_array, float(threshold))


def expand_masks(
    image_array: np.ndarray, seed_pixels: List[Tuple[int, int]], mask_array: np.ndarray
) -> np.ndarray:
    """Backward compatible expand_masks function."""
    return _flood_fill_from_seeds(~_binarize_image_fast(image_array), seed_pixels)


# ---- decimer_segmentation/decimer_segmentation.py ----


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


def oracle_segment(image, result, expand):
    """segment_chemical_structures(image, expand, return_bboxes=True) of 1.7.0 for a BGR image, given
    the model's result for it (a MaskRCNN.detect dict with full-page masks)."""
    masks, bboxes = result["masks"], result["rois"].tolist()
    if expand and len(bboxes) > 0:
        masks = complete_structure_mask(
            image_array=image,
            mask_array=masks,
            max_depiction_size=determine_depiction_size_with_buffer(bboxes),
            debug=False,
        )
    segments, bboxes = apply_masks(image, masks)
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
