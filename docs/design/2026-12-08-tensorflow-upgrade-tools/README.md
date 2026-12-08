# Probe tools for the TensorFlow upgrade (design section 8)

These are the probe scripts that produced the numbers in `../2026-12-08-tensorflow-upgrade.md`.
Two of them need data from outside this folder:

- `reference.py render` needs the two `molecules-*.pdf` files: set `MOLECULES_PDF_DIR` (see its
  docstring).
- `marcus_check.py` needs `backend/tests/fixtures/pdfs/synth_015.pdf` from a MARCUS checkout: set
  `MARCUS_SYNTH_PDF`.

| Script | What it does |
|---|---|
| `reference.py render <pages_dir>` | Renders the 39 reference pages (pdfium, 300 DPI) to PNG, so every setup gets the same pixels. The two `molecules-*.pdf` files come from `Validation/molecules_validation_data.tar.gz`. |
| `reference.py run <pages_dir> <out_dir>` | Raw model output and pipeline output (with and without expansion) per page, one `.npz` each. |
| `reference.py compare <a> <b>` | Compares two runs page by page (expanded boxes and cut-outs, raw counts and masks, scores). |
| `marcus_check.py <out.json>` | MARCUS's segmenter check without MARCUS: `synth_015.pdf`, PyMuPDF 300 DPI RGB, expect 3 per page. |
| `memcheck.py <page.png> <calls>` | RSS over repeated `detect()` calls. |
| `bench.py <label> <pages...>` | Start-up time and `detect()` median and mean. |
| `profile_page.py <pages...>` | cProfile of `segment_chemical_structures(expand=True)`, by pipeline stage. |

`reference-1.6.0-tf2.15.1/` holds the reference run of 1.6.0 (commit `0c3bd96`) made with this setup:

- Python 3.11, TensorFlow 2.15.1, NumPy 1.26.4, OpenCV 4.11.0, on CPU.
- The pages were rendered with pypdfium2 5.15.2 (PDFium 159.0.8149.0).

The `expand=False` comparison is not in `compare()`. It was done separately, on the keys
`bboxes_noexpand` and `segs_noexpand`.

Inline `python -c` commands were used for the speed and loading probes (5.3) and for the
`expand=False` comparison; this folder does not keep them.
