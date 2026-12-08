"""Memory over repeated MaskRCNN.detect() calls: RSS after warmup and after every 25 calls."""

import resource
import sys

import cv2
import psutil

from decimer_segmentation import decimer_segmentation as ds

page = cv2.imread(sys.argv[1])
calls = int(sys.argv[2]) if len(sys.argv) > 2 else 100
model = ds.get_model()
process = psutil.Process()
model.detect([page])
start = process.memory_info().rss / 2**20
print(f"after warmup: {start:.0f} MB", flush=True)
for index in range(1, calls + 1):
    model.detect([page])
    if index % 25 == 0:
        rss = process.memory_info().rss / 2**20
        print(f"after {index} calls: {rss:.0f} MB ({rss - start:+.0f} MB)", flush=True)
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
