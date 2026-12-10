# -*- coding: utf-8 -*-

"""
DECIMER Segmentation Python Package.

Segmentation of chemical structure depictions from scientific literature.


For comments, bug reports or feature requests,
please raise an issue on our GitHub repository.
"""

__version__ = "1.7.0"  # x-release-please-version

__all__ = [
    "decimer_segmentation",
]

import importlib as _importlib
import warnings as _warnings

from .decimer_segmentation import *

# The line above also brings in the new complete_structure_mask, which decimer_segmentation.py
# imports from optimized_complete_structure. Up to 1.6.0 the package-level name was the old one,
# from complete_structure; __getattr__ below still serves the old one.
del complete_structure_mask

# Names that `from .complete_structure import *` gave the package up to 1.6.0. The old module is
# no longer imported with the package (it needs matplotlib and scikit-image); these names load it
# when they are first used, and warn that they will go away.
_OLD_MODULE_NAMES = frozenset(
    {
        "binarize_image", "binary_dilation", "binary_erosion", "complete_structure_mask",
        "detect_horizontal_and_vertical_lines", "detect_lines", "expand_masks",
        "expansion_coordination", "filter_duplicate_masks", "find_equidistant_points",
        "get_seeds", "itertools", "label", "plot_it", "plt", "rgb2gray", "threshold_otsu",
    }
)


def __getattr__(name):
    """Resolve names that are no longer loaded on import.

    ``segmentation_model`` loads the model (see get_model), and the names of the old mask
    expansion load decimer_segmentation.complete_structure.
    """
    if name == "segmentation_model":
        from .decimer_segmentation import get_model

        return get_model()
    if name == "complete_structure":
        # The module's own warning points at importlib, where default filters hide it; warn here
        # too, so that it points at the code that uses the old module.
        _warnings.warn(
            "decimer_segmentation.complete_structure is the old mask expansion and will be "
            "removed; the pipeline uses decimer_segmentation.optimized_complete_structure",
            DeprecationWarning,
            stacklevel=2,
        )
        # import_module, not `from . import ...`: that asks this __getattr__ again, forever
        return _importlib.import_module(f"{__name__}.complete_structure")
    if name in _OLD_MODULE_NAMES:
        _warnings.warn(
            f"decimer_segmentation.{name} is the old mask expansion in "
            "decimer_segmentation.complete_structure and will be removed; the pipeline uses "
            "decimer_segmentation.optimized_complete_structure",
            DeprecationWarning,
            stacklevel=2,
        )
        old_module = _importlib.import_module(f"{__name__}.complete_structure")
        return getattr(old_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
