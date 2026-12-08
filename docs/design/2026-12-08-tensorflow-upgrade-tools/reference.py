"""Make or check reference results of DECIMER Segmentation, to compare TensorFlow setups.

  python reference.py render <pages_dir>
      Render the chosen PDF pages (pdfium, 300 DPI) and copy the images to <pages_dir> as PNG,
      so that every setup gets the very same input pixels.
  python reference.py run <pages_dir> <out_dir>
      For each page image: the raw model output (rois, scores, class ids, masks) and the
      pipeline output with and without mask expansion (boxes, segment hashes). One .npz per page.
  python reference.py compare <out_dir_a> <out_dir_b>
      Compare two runs, page by page.

`render` needs the two molecules PDFs from Validation/molecules_validation_data.tar.gz, extracted
into the folder that the MOLECULES_PDF_DIR environment variable names:
  tar xzf Validation/molecules_validation_data.tar.gz -C <dir> \
      molecules_pdf/molecules-25-01124-v2.pdf molecules_pdf/molecules-25-01152-v2.pdf
  MOLECULES_PDF_DIR=<dir>/molecules_pdf python reference.py render <pages_dir>
"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]  # docs/design/<this folder>/reference.py
DATA = Path(os.environ.get("MOLECULES_PDF_DIR", "molecules_pdf"))
DOCUMENTS = [  # (pdf path, first page, last page), pages counted from 1
    (REPO / "Validation/test_page.pdf", 1, 1),
    (REPO / "Validation/KR102075885B1.pdf", 10, 30),
    (DATA / "molecules-25-01124-v2.pdf", 1, 8),
    (DATA / "molecules-25-01152-v2.pdf", 1, 8),
]
IMAGES = [REPO / "Validation/Abstract1.png"]


def render(pages_dir: Path) -> None:
    import cv2
    from decimer_segmentation import decimer_segmentation as ds

    pages_dir.mkdir(parents=True, exist_ok=True)
    for pdf, first, last in DOCUMENTS:
        for image, page in ds._load_pdf_pages(str(pdf), "pdfium"):
            if first <= page <= last:
                cv2.imwrite(str(pages_dir / f"{pdf.stem}_p{page:03d}.png"), image)
    for path in IMAGES:
        shutil.copy(path, pages_dir / path.name)


def sha(array) -> str:
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()


def run(pages_dir: Path, out_dir: Path) -> None:
    import cv2
    import tensorflow as tf
    from decimer_segmentation import decimer_segmentation as ds

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = ds.get_model()
    load_seconds = time.perf_counter() - t0
    timings = {}
    for path in sorted(pages_dir.glob("*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        raw = model.detect([image], verbose=0)[0]
        t_detect = time.perf_counter() - t0
        t0 = time.perf_counter()
        seg_e, bb_e = ds.segment_chemical_structures(image, expand=True, return_bboxes=True)
        t_expand = time.perf_counter() - t0
        seg_n, bb_n = ds.segment_chemical_structures(image, expand=False, return_bboxes=True)
        timings[path.stem] = {"detect": t_detect, "pipeline_expand": t_expand}
        np.savez_compressed(
            out_dir / f"{path.stem}.npz",
            rois=raw["rois"],
            scores=raw["scores"],
            class_ids=raw["class_ids"],
            masks=np.packbits(raw["masks"].astype(bool), axis=None),
            masks_shape=np.array(raw["masks"].shape),
            bboxes_expand=np.array(bb_e, dtype=np.int64).reshape(-1, 4),
            bboxes_noexpand=np.array(bb_n, dtype=np.int64).reshape(-1, 4),
            segs_expand=np.array([sha(s) for s in seg_e], dtype="U40"),
            segs_noexpand=np.array([sha(s) for s in seg_n], dtype="U40"),
        )
        print(f"{path.stem}: {len(raw['scores'])} detections, {len(seg_e)} expanded segments, "
              f"detect {t_detect:.2f}s, pipeline {t_expand:.2f}s", flush=True)
    meta = {
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "model_load_seconds": load_seconds,
        "timings": timings,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "timings"}))


def compare(a_dir: Path, b_dir: Path) -> None:
    pages = sorted(p.name for p in a_dir.glob("*.npz"))
    assert pages == sorted(p.name for p in b_dir.glob("*.npz")), "different page sets"
    totals = {"pages": 0, "same_boxes_expand": 0, "same_segments_expand": 0,
              "same_raw_count": 0, "same_raw_masks": 0}
    max_score_diff = 0.0
    max_roi_diff = 0
    for name in pages:
        a, b = np.load(a_dir / name), np.load(b_dir / name)
        totals["pages"] += 1
        same_count = a["scores"].shape == b["scores"].shape
        totals["same_raw_count"] += same_count
        if same_count and a["scores"].size:
            max_score_diff = max(max_score_diff, float(np.abs(a["scores"] - b["scores"]).max()))
            max_roi_diff = max(max_roi_diff, int(np.abs(a["rois"] - b["rois"]).max()))
        totals["same_raw_masks"] += bool(np.array_equal(a["masks"], b["masks"]))
        same_boxes = np.array_equal(a["bboxes_expand"], b["bboxes_expand"])
        totals["same_boxes_expand"] += same_boxes
        same_segs = np.array_equal(a["segs_expand"], b["segs_expand"])
        totals["same_segments_expand"] += same_segs
        if not (same_count and same_boxes and same_segs):
            print(f"DIFF {name}: detections {a['scores'].size} vs {b['scores'].size}, "
                  f"expanded boxes {a['bboxes_expand'].tolist()} vs {b['bboxes_expand'].tolist()}")
    print(json.dumps(totals))
    print(f"max score difference {max_score_diff:.2e}, max box corner difference {max_roi_diff} px")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "render":
        render(Path(sys.argv[2]))
    elif command == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif command == "compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
