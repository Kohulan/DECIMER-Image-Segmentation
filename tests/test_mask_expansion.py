import pytest
import numpy as np

from decimer_segmentation.complete_structure import (
    binarize_image,
    get_seeds,
    expand_masks,
    expansion_coordination,
    detect_horizontal_and_vertical_lines,
)

# This module uses the old mask expansion on purpose.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def test_binarize_image():
    test_image_array = np.array([[255, 255, 255], [0, 0, 0], [255, 255, 255]])
    test_threshold = "otsu"
    expected_result = np.array([True, False, True])
    actual_result = binarize_image(test_image_array, test_threshold)
    assert np.array_equal(expected_result, actual_result)


def test_get_seeds():
    # True is white: the only dark pixel is in the middle, inside the inner 80 % of the mask
    test_image_array = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)
    test_mask_array = np.ones(test_image_array.shape, dtype=bool)
    exclusion_mask = np.zeros(test_image_array.shape, dtype=bool)
    actual_result = get_seeds(test_image_array, test_mask_array, exclusion_mask)
    assert actual_result == [(1, 1)]


def test_expand_masks():
    # True is white: the dark object is the two pixels on the left; the seed (x=0, y=0) is in it
    test_image_array = np.array([(False, False, True, True, True)])
    test_seed_pixels = [(0, 0)]
    test_mask_array = np.array([(True, True, False, True, True)])
    expected_result = np.array([(True, True, False, False, False)])
    actual_result = expand_masks(
        test_image_array,
        test_seed_pixels,
        test_mask_array,
    )
    np.testing.assert_array_equal(actual_result, expected_result)


def test_expansion_coordination():
    test_image_array = np.array([(False, False, True, True, True)])
    test_mask_array = np.array([(True, True, False, True, True)])
    expected_result = np.array([(True, True, False, False, False)])
    actual_result = expansion_coordination(
        test_mask_array, test_image_array, np.zeros(test_image_array.shape, dtype=bool)
    )
    np.testing.assert_array_equal(actual_result, expected_result)


def test_detect_horizontal_and_vertical_lines():
    test_image = np.array([[False] * 20] * 20)
    test_image[9] = np.array([True] * 20)
    test_image[2][3] = True
    expected_result = np.array([[False] * 20] * 20)
    expected_result[9] = np.array([True] * 20)
    actual_result = detect_horizontal_and_vertical_lines(~test_image, (2, 2))
    np.testing.assert_array_equal(expected_result, actual_result)

