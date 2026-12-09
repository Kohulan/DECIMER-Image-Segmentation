"""The old mask expansion, decimer_segmentation.complete_structure, still gives the masks of 1.6.0.

The pipeline uses optimized_complete_structure; the old module stays for code that calls it.
"""

import pytest
import numpy as np

from decimer_segmentation import complete_structure
from tests.golden import legacy_case, legacy_expected

# This module uses the old mask expansion on purpose.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def test_old_complete_structure_mask_matches_1_6_0():
    image, masks, max_depiction_size = legacy_case()

    result = complete_structure.complete_structure_mask(image, masks, max_depiction_size)

    assert np.array_equal(result, legacy_expected())
