"""MARCUS's segmenter check, without MARCUS: synth_015.pdf, 5 pages, v1 found 3 structures per page.

Pages are rendered as MARCUS does (PyMuPDF, 300 DPI, alpha=False, RGB) and passed as RGB arrays to
segment_chemical_structures(page, expand=True, return_bboxes=True), as MARCUS's DecimerSegmenter does.
Prints the per-page counts and saves the boxes to <out.json> for comparing setups.
"""

import json
import os
import sys

import numpy as np
import pymupdf
import tensorflow as tf

from decimer_segmentation import segment_chemical_structures

# Path to backend/tests/fixtures/pdfs/synth_015.pdf in a MARCUS checkout.
PDF = os.environ.get("MARCUS_SYNTH_PDF", "synth_015.pdf")
V1_PER_PAGE = [3, 3, 3, 3, 3]

doc = pymupdf.open(PDF)
zoom = 300 / 72
per_page, boxes = [], []
for index in range(doc.page_count):
    pix = doc[index].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    page = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n).copy()
    segments, bboxes = segment_chemical_structures(page, expand=True, return_bboxes=True)
    per_page.append(len(segments))
    boxes.append([[int(v) for v in b] for b in bboxes])
doc.close()
print(f"TF {tf.__version__}: per page {per_page}, v1 {V1_PER_PAGE}, match {per_page == V1_PER_PAGE}")
with open(sys.argv[1], "w") as handle:
    json.dump({"per_page": per_page, "boxes": boxes}, handle)
