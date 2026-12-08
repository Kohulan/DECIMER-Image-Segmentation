"""Speed of one setup: start-up (import + build + load + warm-up) and detect() per page (median of reps).

  python bench.py <label> <page.png> [<page.png> ...]
"""

import statistics
import sys
import time

t0 = time.perf_counter()
import cv2  # noqa: E402

from decimer_segmentation import decimer_segmentation as ds  # noqa: E402

model = ds.get_model()
startup = time.perf_counter() - t0
label, paths = sys.argv[1], sys.argv[2:]
images = [cv2.imread(p) for p in paths]
for image in images:  # one untimed call per page size
    model.detect([image])
times = []
for _ in range(3):
    for image in images:
        t = time.perf_counter()
        model.detect([image])
        times.append(time.perf_counter() - t)
print(f"{label}: start-up {startup:.1f} s, detect median {statistics.median(times):.3f} s, "
      f"mean {statistics.mean(times):.3f} s over {len(times)} calls", flush=True)
