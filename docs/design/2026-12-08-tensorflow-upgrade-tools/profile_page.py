"""Where the time goes on one page: cProfile of segment_chemical_structures(expand=True) after warm-up.

  python profile_page.py <page.png> [<page.png> ...]
"""

import cProfile
import pstats
import sys
import time

import cv2

from decimer_segmentation import decimer_segmentation as ds

model = ds.get_model()
for path in sys.argv[1:]:
    image = cv2.imread(path)
    ds.segment_chemical_structures(image, expand=True)  # warm caches for this size
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    segments = ds.segment_chemical_structures(image, expand=True)
    profiler.disable()
    total = time.perf_counter() - start
    print(f"\n=== {path}: {len(segments)} segments, {total:.2f} s")
    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative")
    wanted = [
        "segment_chemical_structures", "get_expanded_masks", "get_mrcnn_results", "detect",
        "predict_on_batch", "mold_inputs", "unmold_detections", "unmold_mask",
        "complete_structure_mask", "_binarize_image_fast", "_create_exclusion_mask",
        "_detect_horizontal_vertical_lines", "_detect_hough_lines", "_expand_masks_parallel",
        "_expand_single_mask", "_get_seed_pixels", "_flood_fill_from_seeds",
        "_filter_duplicate_masks", "apply_masks", "_apply_single_mask", "_sort_segments_bboxes",
    ]
    rows = []
    for (filename, line, name), (cc, nc, tt, ct, callers) in stats.stats.items():
        if name in wanted and "decimer_segmentation" in filename or name == "predict_on_batch":
            rows.append((ct, nc, name))
    for ct, nc, name in sorted(rows, reverse=True):
        print(f"  {name:36s} {ct:7.2f} s  ({nc} calls)")
