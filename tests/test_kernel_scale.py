"""The kernel that joins atom labels to their bonds follows the drawing on images cut from a page.

Up to 1.7.3 the mask expansion sized its kernel from the image width only (width // 185: 13 px on a 300 dpi
A4 page). An image of one structure cut from such a page is narrower, but its drawing is not smaller: an
857 px crop got 4 px, too small to join an atom label to its bond, so the box cut the label off. Now the
kernel is at least twice the line width of the drawing in the masks; on a page the width rule still gives
the larger kernel, so pages keep their results.
"""

import cv2
import numpy as np
import pytest

from decimer_segmentation import optimized_complete_structure as ocs
from decimer_segmentation.decimer_segmentation import determine_depiction_size_with_buffer
from tests import oracle_postprocess as oracle


def drawing(width, scale=1.0):
    """A bond and an "H" label `width` px wide image; sizes at scale 1: lines 4 px wide, the bond 400 px long,
    the label 40 px tall and 6 px after the bond's end. The mask covers the bond only (the label is outside)."""

    def px(value):
        return int(round(value * scale))

    image = np.full((px(400), width, 3), 255, np.uint8)
    line, y = px(4), px(200)
    image[y:y + line, px(100):px(500)] = 0  # the bond
    x = px(500) + px(6)  # the label begins after a gap of 6 px
    image[y - px(20):y + px(20), x:x + line] = 0  # the "H": left bar, right bar, cross bar
    image[y - px(20):y + px(20), x + px(20):x + px(20) + line] = 0
    image[y:y + line, x:x + px(20) + line] = 0
    mask = np.zeros(image.shape[:2], bool)
    mask[px(150):px(250), px(90):px(500)] = True
    return image, mask


def expand(image, mask):
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    size = determine_depiction_size_with_buffer([(rows[0], cols[0], rows[-1] + 1, cols[-1] + 1)])
    return ocs.complete_structure_mask(image, mask[:, :, None], size), size


@pytest.mark.parametrize("width, scale", [(860, 1.0), (430, 0.5)], ids=["crop", "crop at half size"])
def test_a_label_beyond_the_width_kernel_is_joined_on_a_small_image(width, scale):
    image, mask = drawing(width, scale)
    assert ocs._binarize_image_fast(image, 0.72)[mask].min() == 0  # precondition: the mask holds ink

    expanded, _ = expand(image, mask)

    ink = image.min(axis=2) < 128
    assert expanded.shape[2] == 1
    assert expanded[:, :, 0][ink].all(), "the label is not in the expanded mask"


def test_thicker_slanted_bonds_set_the_line_width():
    """As in a crop scaled up 2x: level bonds 6 px wide, slanted bonds 8 px wide (smoothed edges), and a label
    14 px after the end of a level bond. Only a kernel from the thicker bonds (16) joins it; the median line
    width (6, kernel 12) does not."""
    image = np.full((900, 1720, 3), 255, np.uint8)
    image[450:456, 200:1000] = 0  # a level bond, 800 px long
    yy, xx = np.mgrid[0:900, 0:1720]
    for degrees in (-30, 30):  # two slanted bonds, 400 px long
        angle = np.deg2rad(degrees)
        along = (xx - 200) * np.cos(angle) + (yy - 453) * np.sin(angle)
        across = np.abs((yy - 453) * np.cos(angle) - (xx - 200) * np.sin(angle))
        image[(across < 4) & (along >= 0) & (along <= 400)] = 0
    x = 1014  # the "H"
    image[410:496, x:x + 6] = 0
    image[410:496, x + 40:x + 46] = 0
    image[450:456, x:x + 46] = 0
    mask = np.zeros(image.shape[:2], bool)
    mask[200:700, 150:1001] = True

    expanded, _ = expand(image, mask)

    assert expanded.shape[2] == 1
    assert expanded[:, :, 0][image.min(axis=2) < 128].all(), "the label is not in the expanded mask"


def test_a_page_keeps_the_kernel_of_its_width():
    image, mask = drawing(2481)  # a 300 dpi A4 page: width // 185 = 13, twice the line width = 8

    expanded, size = expand(image, mask)

    assert np.array_equal(expanded, oracle.complete_structure_mask(image, mask[:, :, None], size))


def test_a_filled_area_in_another_mask_keeps_the_kernel_of_a_page():
    drawn, mask = drawing(2481)
    image = np.full((1200, 2481, 3), 255, np.uint8)
    image[:400] = drawn
    image[600:900, 1500:1800] = 0  # a filled area, such as a photo, that the model took for a structure
    masks = np.zeros((1200, 2481, 2), bool)
    masks[:400, :, 0] = mask
    masks[590:910, 1490:1810, 1] = True
    size = determine_depiction_size_with_buffer([(150, 90, 250, 500), (590, 1490, 910, 1810)])

    expanded = ocs.complete_structure_mask(image, masks, size)

    assert np.array_equal(expanded, oracle.complete_structure_mask(image, masks, size))


def test_the_kernel_is_twice_the_line_width_inside_the_masks():
    image, mask = drawing(860)
    binarized = ocs._binarize_image_fast(image, 0.72)

    assert ocs._line_width(~binarized & mask) == 4
    assert ocs._blur_factor(860, binarized, [ocs._tight((0, 0), mask)]) == 8
    assert ocs._blur_factor(2481, binarized, [ocs._tight((0, 0), mask)]) == 13


def test_masks_without_ink_keep_the_kernel_of_the_width():
    image, mask = drawing(860)
    binarized = ocs._binarize_image_fast(image, 0.72)
    white = np.zeros_like(mask)
    white[350:390, 10:50] = True  # nothing is drawn there

    assert ocs._line_width(~binarized & white) == 0
    assert ocs._blur_factor(860, binarized, [ocs._tight((0, 0), white), None]) == 4
    assert ocs._blur_factor(100, binarized, [ocs._tight((0, 0), white)]) == 2
    # a mask without ink does not count: the drawing's mask sets the kernel
    assert ocs._blur_factor(860, binarized, [ocs._tight((0, 0), white), ocs._tight((0, 0), mask)]) == 8


def test_the_lower_middle_line_width_of_the_masks_counts():
    ink = np.zeros((300, 900), bool)
    ink[50:54, 20:280] = True  # 4 px wide
    ink[50:56, 320:580] = True  # 6 px wide
    ink[100:280, 620:880] = True  # a filled area: about 180 px "wide"
    binarized = ~ink
    masks = [np.zeros_like(ink) for _ in range(3)]
    masks[0][40:70, 10:290] = True
    masks[1][40:70, 310:590] = True
    masks[2][90:290, 610:890] = True
    items = [ocs._tight((0, 0), m) for m in masks]

    assert ocs._blur_factor(900, binarized, items) == 12  # widths 4, 6 and 180: 6 counts
    assert ocs._blur_factor(900, binarized, items[:1] + items[2:]) == 8  # widths 4 and 180: 4 counts


def test_the_line_width_is_measured_across_lines_at_any_angle():
    yy, xx = np.mgrid[0:200, 0:200]
    for width in (2, 4, 6, 8):  # an even number of pixels
        for degrees in range(0, 180, 15):
            angle = np.deg2rad(degrees)
            distance = np.abs((xx - 100) * np.sin(angle) - (yy - 100) * np.cos(angle))
            ink = (distance < width / 2) & ((xx - 100) ** 2 + (yy - 100) ** 2 < 80 ** 2)
            assert width <= ocs._line_width(ink) <= width + 1.25, (width, degrees)


@pytest.mark.parametrize("thickness", [3, 4])
def test_a_page_with_slanted_smooth_lines_keeps_the_kernel_of_its_width(thickness):
    image = np.full((800, 2481, 3), 255, np.uint8)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]
    ring = np.array([[400 + 120 * np.cos(a), 400 + 120 * np.sin(a)] for a in angles], np.int32)
    cv2.polylines(image, [ring], True, (0, 0, 0), thickness, cv2.LINE_AA)
    mask = np.zeros(image.shape[:2], bool)
    mask[250:550, 250:550] = True

    assert ocs._blur_factor(2481, ocs._binarize_image_fast(image, 0.72), [ocs._tight((0, 0), mask)]) == 13


def test_the_box_edge_counts_as_background():
    line = np.ones((4, 100), bool)  # a mask that is exactly a 4 px line: its box holds only ink

    assert ocs._line_width(line) == 4


def test_a_few_filled_wedges_do_not_count():
    ink = np.zeros((500, 900), bool)
    for i in range(20):  # 20 bonds 4 px wide and 60 px long, level and upright
        y, x = 40 + (i // 5) * 100, 40 + (i % 5) * 160
        ink[y:y + 4, x:x + 60] = True
        ink[y + 10:y + 70, x + 80:x + 84] = True
    yy, xx = np.mgrid[0:500, 0:900]
    for j in range(3):  # 3 filled wedges: from a tip to a base 16 px wide over 60 px
        tip_x, tip_y = 100 + j * 250, 460
        along = xx - tip_x
        ink |= (along >= 0) & (along <= 60) & (np.abs(yy - tip_y) <= along * 8 / 60)

    assert ocs._line_width(ink) == 4
