"""
DECIMER Segmentation - Mask Expansion Module

Optimized implementation for expanding chemical structure masks to capture
complete molecular structures from scientific literature images.

This module replaces both complete_structure.py and optimized_complete_structure.py
with a unified, production-optimized implementation.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple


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
        Expanded masks array of shape (height, width, num_masks), without duplicates
    """
    if mask_array.size == 0 or mask_array.shape[2] == 0:
        return mask_array

    items = [
        _tight((0, 0), mask_array[:, :, index].astype(bool, copy=False))
        for index in range(mask_array.shape[2])
    ]
    expanded = _expand_items(image_array, items, max_depiction_size, debug=debug)
    return _items_to_masks(expanded, image_array.shape)


def _items_to_masks(items: list, shape) -> np.ndarray:
    """Full-page bool masks (H, W, N) of (box, crop) items; a None item is an all-False mask."""
    masks = np.zeros(tuple(shape[:2]) + (len(items),), dtype=bool)
    for index, item in enumerate(items):
        if item is not None:
            (y0, x0, y1, x1), crop = item
            masks[y0:y1, x0:x1, index] = crop
    return masks


def _tight(origin, mask: np.ndarray):
    """((y0, x0, y1, x1), crop) of the pixels of `mask`, a box mask whose top left corner is at
    `origin` = (y, x) on the page; None if it has no pixel. The coordinates are np.int64."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    y, x = np.int64(origin[0]), np.int64(origin[1])
    return (y + r0, x + c0, y + r1, x + c1), mask[r0:r1, c0:c1]


def _expand_items(
    image: np.ndarray,
    items: list,
    max_depiction_size: Tuple[int, int],
    debug: bool = False,
) -> list:
    """
    Expand masks to complete structures: the expansion of complete_structure_mask, without
    full-page arrays per mask.

    Args:
        image: The page (BGR, or gray)
        items: One per mask, as _tight() gives them: ((y0, x0, y1, x1), bool crop), or None for
            a mask without any pixel
        max_depiction_size: (height, width) for the line detection thresholds
        debug: If True, display intermediate results (requires matplotlib)

    Returns:
        One item per distinct expanded mask, in the order of first occurrence: ((y0, x0, y1, x1),
        crop) with np.int64 coordinates and the bool crop at that tight box, or None for a mask
        without any pixel.
    """
    height, width = image.shape[:2]

    # Page level, as before: binarize, erode, find the lines to exclude, label the components.
    binarized = _binarize_image_fast(image, threshold=0.72)
    if debug:
        _debug_plot(binarized, "Binarized Image")
    segmentation_mask = np.zeros((height, width), dtype=bool)
    for item in items:
        if item is not None:
            (y0, x0, y1, x1), crop = item
            segmentation_mask[y0:y1, x0:x1] |= crop
    blur_factor = _blur_factor(width, binarized, items)
    kernel = np.ones((blur_factor, blur_factor), dtype=np.uint8)
    eroded = cv2.erode(binarized.astype(np.uint8) * 255, kernel, iterations=1) > 127
    if debug:
        _debug_plot(eroded, "Eroded Image")

    exclusion_mask = _create_exclusion_mask(
        binarized, eroded, segmentation_mask, max_depiction_size, kernel, debug=debug
    )
    working = eroded.copy()
    working[exclusion_mask] = True  # excluded pixels count as white background
    if debug:
        _debug_plot(working, "Working Image with Exclusions")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~working).astype(np.uint8), connectivity=8
    )

    selected = np.zeros(count, dtype=bool)
    seen = set()
    expanded = []
    for item in items:
        item = _expand_one(item, working, labels, stats, selected)
        key = None if item is None else (*item[0], item[1].tobytes())
        if key not in seen:
            seen.add(key)
            expanded.append(item)
    return expanded


def _expand_one(item, working, labels, stats, selected):
    """Expand one tight (box, crop) mask to the components its seed pixels touch.

    Seeds are the dark pixels of the mask in the inner 80 % of its box (at most about 1000 of
    them, every step-th in row order); a mask without seeds stays as it is.
    """
    if item is None:
        return None
    (y0, x0, y1, x1), crop = item
    y_margin = (y1 - 1 - y0) * 0.1
    x_margin = (x1 - 1 - x0) * 0.1
    iy0, iy1 = int(y0 + y_margin), int(y1 - 1 - y_margin) + 1
    ix0, ix1 = int(x0 + x_margin), int(x1 - 1 - x_margin) + 1
    seeds = crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] & ~working[iy0:iy1, ix0:ix1]
    seed_y, seed_x = np.nonzero(seeds)
    if seed_y.size == 0:
        return item
    step = max(1, seed_y.size // 1000)
    # Seeds are pixels of ~working, which are all labelled (> 0), so `found` is never empty.
    found = np.unique(labels[iy0:iy1, ix0:ix1][seed_y[::step], seed_x[::step]])
    left = stats[found, cv2.CC_STAT_LEFT]
    top = stats[found, cv2.CC_STAT_TOP]
    right = (left + stats[found, cv2.CC_STAT_WIDTH]).max()
    bottom = (top + stats[found, cv2.CC_STAT_HEIGHT]).max()
    top, left = top.min(), left.min()
    selected[found] = True
    crop = selected[labels[top:bottom, left:right]]
    selected[found] = False
    return (np.int64(top), np.int64(left), np.int64(bottom), np.int64(right)), crop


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

    if gray.dtype == np.uint8:
        # The same float32 expression as below, evaluated once for each of the 256 values.
        table = (np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0) > threshold
        return cv2.LUT(gray, table.astype(np.uint8)).view(bool)

    # Normalize to 0-1 range
    normalized = gray.astype(np.float32) / 255.0

    return normalized > threshold


def _blur_factor(width: int, binarized: np.ndarray, items: list) -> int:
    """Side of the square kernel that joins a structure's atom labels to its bonds (in pixels).

    A page gets 1/185 of its width: 13 px on a 300 dpi A4 page. An image cut from a page is narrower, but
    its drawing is not smaller, so the kernel is at least twice the line width of the drawing. The line
    width is measured in each mask; of these, the lower middle value counts, so that one mask on a filled
    area (a photo, a dark box) cannot set it. On a page the width gives the larger kernel, so pages keep
    the kernel they had before.
    """
    widths = []
    for item in items:
        if item is not None:
            (y0, x0, y1, x1), crop = item
            line_width = _line_width(~binarized[y0:y1, x0:x1] & crop)
            if line_width > 0:
                widths.append(line_width)
    line_width = sorted(widths)[(len(widths) - 1) // 2] if widths else 0.0
    return max(2, width // 185, int(2 * line_width))


def _line_width(ink: np.ndarray) -> float:
    """Width of the thicker lines of `ink`, measured across the lines at any angle; 0.0 without ink.

    Twice the distance to the background on the middle lines of the ink (the pixels where the distance has
    a local maximum), at the 85th percentile: exact for lines an even number of pixels wide, one pixel more
    for odd. A drawing's bonds are often thicker than its letters, and slanted bonds with smoothed edges
    thicker than level ones; the kernel must follow the bonds. A few filled wedges do not count.
    """
    if not ink.any():
        return 0.0
    ink = np.pad(ink, 1)  # pixels outside the box count as background
    distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    middle = ink & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)))
    return float(2 * np.percentile(distance[middle], 85))


def _create_exclusion_mask(
    binarized: np.ndarray,
    eroded: np.ndarray,
    segmentation_mask: np.ndarray,
    max_depiction_size: Tuple[int, int],
    kernel: np.ndarray,
    debug: bool = False,
) -> np.ndarray:
    """
    Create a mask of regions to exclude from expansion (lines, tables, etc.).

    Args:
        binarized: Binarized image
        eroded: Eroded image
        segmentation_mask: Union of the detection masks (H, W), bool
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


# OpenCV 5 opens with long line kernels fast; OpenCV 4 takes about a second a page. There the line masks are
# counted (_open_line), which gives the same masks.
_COUNT_LINES = int(cv2.__version__.split(".")[0]) < 5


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

    if _COUNT_LINES:
        horizontal_mask = _open_line(img_uint8, structure_width, True)
        vertical_mask = _open_line(img_uint8, structure_height, False)
    else:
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


def _open_line(image: np.ndarray, length: int, horizontal: bool) -> np.ndarray:
    """The same array as cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=2), by counting.

    `kernel` is a rect of `length` pixels along one axis (horizontal: (length, 1), else (1, length)). `image` is
    2-D uint8 with values 0 or 255 only; for other values the result differs from OpenCV's.

    Two openings with a line of n pixels are one opening with a line of m = 2n - 1 pixels, anchored at 2 * (n // 2),
    as OpenCV does it. The window of pixel x along the axis is [x - a, x - a + m - 1]. Erosion: the pixel stays if all
    m pixels of its window are set, where pixels outside the image count as set; so it counts the unset pixels, and
    the box filter's zero border adds none. Dilation: the pixel is set if any eroded pixel lies in its window, where
    pixels outside count as not set. The counts keep the image's size, whatever the kernel length.

    Only row filters run: a column filter keeps OpenCV buffers of the kernel's height at the image width, so the
    vertical pass runs on the transposed image. The counts are 16-bit: exact for m < 65536; above that they
    saturate, which still keeps zero and non-zero apart, the only thing read.
    """
    rows = image if horizontal else cv2.transpose(image)
    m = 2 * length - 1
    a = 2 * (length // 2)

    def window_counts(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(  # kernel (width, height) = (m, 1), anchor (x, y) = (a, 0)
            values, cv2.CV_16U, (m, 1), anchor=(a, 0), normalize=False, borderType=cv2.BORDER_CONSTANT
        )

    eroded = (window_counts((rows == 0).astype(np.uint8)) == 0).astype(np.uint8)
    opened = (window_counts(eroded) > 0).astype(np.uint8) * 255
    return opened if horizontal else cv2.transpose(opened)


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
        pass  # Matplotlib not available


# Backward compatibility aliases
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
