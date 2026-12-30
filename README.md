<img src="assets/readme/hero.svg" width="100%" alt="DECIMER Segmentation. A journal page lies on a cutting mat. One chemical structure on the page is marked with a box and a mask; two others are already cut out and lie beside the page.">

<p align="center">
  <a href="https://pypi.org/project/decimer-segmentation/"><img src="https://img.shields.io/pypi/v/decimer-segmentation?style=flat-square&label=PyPI&color=1C5845" alt="PyPI version"></a>
  <a href="https://pypi.org/project/decimer-segmentation/"><img src="https://img.shields.io/badge/Python-3.10%E2%80%933.14-1C5845?style=flat-square" alt="Python 3.10 to 3.14"></a>
  <a href="https://www.tensorflow.org"><img src="https://img.shields.io/badge/TensorFlow-2.12%E2%80%932.22-1C5845?style=flat-square" alt="TensorFlow 2.12 to 2.22"></a>
  <a href="https://github.com/Kohulan/DECIMER-Image-Segmentation/actions/workflows/check_errors_and_test.yml"><img src="https://img.shields.io/github/actions/workflow/status/Kohulan/DECIMER-Image-Segmentation/check_errors_and_test.yml?branch=master&style=flat-square&label=tests" alt="Tests"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-1C5845?style=flat-square" alt="MIT License"></a>
  <br>
  <a href="https://doi.org/10.1186/s13321-021-00496-1"><img src="https://img.shields.io/badge/Paper-J.%20Cheminform.%2013%2C%2020%20(2021)-D1007A?style=flat-square" alt="Paper: J. Cheminform. 13, 20 (2021)"></a>
  <a href="https://doi.org/10.5281/zenodo.10663579"><img src="https://img.shields.io/badge/Model-10.5281%2Fzenodo.10663579-D1007A?style=flat-square" alt="Model DOI 10.5281/zenodo.10663579"></a>
  <a href="https://zenodo.org/badge/latestdoi/268631290"><img src="https://zenodo.org/badge/268631290.svg" alt="Code DOI"></a>
</p>

<p align="center"><code>pip install decimer-segmentation</code></p>

<p align="center">
  <b><a href="https://decimer.ai">Try it at decimer.ai</a></b>
  &nbsp;·&nbsp; <a href="#install">Install</a>
  &nbsp;·&nbsp; <a href="#quick-start">Quick start</a>
  &nbsp;·&nbsp; <a href="#python-api">Python API</a>
  &nbsp;·&nbsp; <a href="#speed">Speed</a>
  &nbsp;·&nbsp; <a href="#settings">Settings</a>
  &nbsp;·&nbsp; <a href="#citation">Cite</a>
</p>

Chemistry has accumulated vast amounts of knowledge about chemical compounds, structures and properties across
countless scientific publications. DECIMER Segmentation is the first open-source, deep learning-based tool designed to
automatically recognize and extract chemical structure depictions from scientific documents. It reads modern PDFs,
scanned historical pages and bitmap images from any publisher, finds the structures on each page, and cuts them out.

This is the first step of optical chemical structure recognition (OCSR): before a structure can be recognized, it has
to be found. The cut-outs go straight into [DECIMER Image Transformer](https://github.com/Kohulan/DECIMER-Image_Transformer),
which turns each one into a SMILES string.

## What's new in 1.7.0

- **Runs on current TensorFlow:** TensorFlow 2.12 to 2.22 (Keras 2 and Keras 3), NumPy 2, OpenCV 5 and Python 3.12
  to 3.14, with the same results ([Upgrade notes](#upgrade-notes)).
- **Faster, with the same results:** 2.0× on dense patent pages, 7.5× on a page with 65 structures, with 47 % less
  peak memory ([Speed](#speed)).
- **`set_inference_config()` changes only the settings you give it**
  ([#131](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues/131), [Settings](#settings)).
- **A lighter install and import:** no matplotlib or scikit-image at import, and no `numba`, `IPython` or `requests`.

Upgrading needs no code change, unless you call `set_inference_config()` or your own code needs `numba`, `IPython` or
`requests`. Every change is listed in [Upgrade notes](#upgrade-notes).

## Install

```bash
pip install decimer-segmentation
```

| | Supported |
|---|---|
| Python | 3.10 to 3.14 |
| TensorFlow | 2.12 to 2.22 (Keras 2 up to TensorFlow 2.15, Keras 3 from TensorFlow 2.16) |
| NumPy | 1.22 to 2.5 (NumPy 2.6.0 breaks `import tensorflow` on TensorFlow 2.20 to 2.22.1) |
| OpenCV | 4 and 5 |

The package works with the TensorFlow that you already have in that range; pip does not change it. A plain
`pip install decimer-segmentation` reads PDFs: no extra program is needed (see [Reading PDFs](#reading-pdfs)).

**Hardware.** Any modern CPU works. A CUDA-compatible GPU with the matching drivers is recommended: it is
significantly faster, above all for large batch jobs.

We strongly recommend a Conda environment.

<details>
<summary><b>Install in a Conda environment, from PyPI (stable release)</b></summary>

```bash
# Install Miniconda first, if you do not have it
# Linux
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
# macOS
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
bash Miniconda3-latest-MacOSX-x86_64.sh

# Create and activate the environment
conda create --name DECIMER_IMGSEG python=3.10
conda activate DECIMER_IMGSEG

# Install from PyPI
pip install decimer-segmentation

# Optional: PyMuPDF as an alternative PDF reader (licensed under the AGPL-3.0)
pip install "decimer-segmentation[pdf]"
```

</details>

<details>
<summary><b>Install from GitHub (development version)</b></summary>

```bash
# Clone the repository
git clone https://github.com/Kohulan/DECIMER-Image-Segmentation.git
cd DECIMER-Image-Segmentation

# Create and activate a conda environment
conda create --name DECIMER_IMGSEG python=3.10
conda activate DECIMER_IMGSEG

# Install dependencies
conda install pip
python -m pip install -U pip

# Install DECIMER-Segmentation
pip install .

# Optional: PyMuPDF as an alternative PDF reader (licensed under the AGPL-3.0)
pip install ".[pdf]"
```

</details>

### The model is downloaded on first use

Importing `decimer_segmentation` does not download or load anything. The first segmentation (or an explicit call to
`decimer_segmentation.get_model()`) downloads the Mask R-CNN weights (about 270 MB) if they are missing, loads the
model and keeps it for later calls. The weights live in `$PYSTOW_HOME/DECIMER-Segmentation_model/`
(`~/.data/DECIMER-Segmentation_model/` by default); weights that are already there are used without network access.

## Quick start

**From the command line,** with the script in this repository:

```bash
python3 segment_structures_in_document.py your_document.pdf
```

The segments are saved in `your_document.pdf_output/segments/` (or in `<dir>/segments/` with `--output_dir <dir>`).
Each structure is saved three times: as cut out (`your_document_orig_0.png`, ...), in black and white (`_bnw_`) and as
a 299 × 299 square (`_norm_`).

**From Python:**

```python
from decimer_segmentation import segment_chemical_structures_from_file

segments = segment_chemical_structures_from_file("your_document.pdf")
print(f"Found {len(segments)} chemical structures")
```

Each segment is a numpy array (an image) that holds one structure. For more examples, open the
**[Jupyter notebook](https://github.com/Kohulan/DECIMER-Image-Segmentation/blob/master/DECIMER_Segmentation_notebook.ipynb)**.

## How it works

<img src="assets/readme/pipeline.svg" width="100%" alt="How DECIMER Segmentation works, in four steps: 1, read the page; 2, Mask R-CNN gives every structure a box and a mask; 3, the mask grows until it covers the whole drawing; 4, each structure is cut out, with its box and page number.">

DECIMER Segmentation works in two stages. In the **detection stage**, a Mask R-CNN model looks at the page and makes a
mask for each chemical structure that it finds. A mask can miss part of a drawing, so in the **post-processing stage**
each mask is expanded until it covers the complete structure. The structure is then cut out of the page.

## Python API

### Segment a page image

```python
import cv2
from decimer_segmentation import segment_chemical_structures

page_image = cv2.imread("path/to/scanned_page.png")

segments = segment_chemical_structures(page_image)

for idx, structure in enumerate(segments):
    cv2.imwrite(f"structure_{idx}.png", structure)
```

| Argument | Default | What it does |
|---|---|---|
| `expand` | `True` | Expands each mask so that it covers the complete structure |
| `visualization` | `False` | Shows the masks and boxes on the page (in Jupyter) |
| `return_bboxes` | `False` | Also returns one bounding box per segment: `(segments, bboxes)` |

### Segment a PDF or an image file

`segment_chemical_structures_from_file` takes a PDF or an image file (PNG, JPEG, ...), as in the
[Quick start](#quick-start). To find out where each structure was found, ask for the bounding boxes and the page numbers:

```python
from decimer_segmentation import segment_chemical_structures_from_file

segments, bboxes, page_numbers = segment_chemical_structures_from_file(
    "path/to/document.pdf",
    return_bboxes=True,         # (y0, x0, y1, x1) in pixels of the page image
    return_page_numbers=True,   # the page of the PDF, counted from 1
)

for segment, bbox, page_number in zip(segments, bboxes, page_numbers):
    print(f"Page {page_number}: structure at {bbox}")
```

There is one bounding box and one page number per segment, in the order of the segments. The pages of a PDF are
rendered at 300 DPI, and the bounding boxes are in pixels of these page images. Every segment of an image file is on
page 1. Which values are returned depends on the two options:

| `return_bboxes` | `return_page_numbers` | Returns |
|---|---|---|
| `False` (default) | `False` (default) | `segments` |
| `True` | `False` | `(segments, bboxes)` |
| `False` | `True` | `(segments, page_numbers)` |
| `True` | `True` | `(segments, bboxes, page_numbers)` |

`segment_chemical_structures_from_file` also takes `pdf_backend` (see [Reading PDFs](#reading-pdfs)) and
`batch_size` (see [Speed](#speed)) as keyword arguments.

### Segment many files

```python
from pathlib import Path

import cv2
from decimer_segmentation import segment_chemical_structures_from_file


def batch_segment(input_dir, output_dir):
    """Segment every PDF in input_dir; save the structures of each file in a folder of its own."""
    for pdf_file in sorted(Path(input_dir).glob("*.pdf")):
        segments = segment_chemical_structures_from_file(str(pdf_file))

        file_output_dir = Path(output_dir) / pdf_file.stem
        file_output_dir.mkdir(parents=True, exist_ok=True)
        for idx, segment in enumerate(segments):
            cv2.imwrite(str(file_output_dir / f"structure_{idx:03d}.png"), segment)

        print(f"{pdf_file.name}: {len(segments)} structures")


batch_segment("input_pdfs/", "output_structures/")
```

The model is loaded once and kept, so the files after the first one start at once.

## Speed

<img src="assets/readme/speed.svg" width="100%" alt="Bar charts of the first four rows of the speed table below: 1.6.0 against 1.7.0 on the same machine.">

| Measured on the same machine | 1.6.0 | 1.7.0 | |
|---|---|---|---|
| 39 pages, mostly dense patent pages | 161 s | 80 s | 2.0× faster |
| A patent page with 65 structures | 20.1 s | 2.7 s | 7.5× faster |
| Peak memory on that page, model included | 2,855 MB | 1,514 MB | 47 % less |
| Two sparse journal pages, time per page | 1.9 s | 1.7 s | about the same |
| Start-up (import, load and warm up the model) | 19.1 s | 16.2 s | about the same |

Medians of 3 runs, taken in turn, with TensorFlow 2.15.1 on a CPU (a shared virtual machine with 60 vCPUs, Xeon Gold 6230, load 30 to 54). Both versions give identical results on these pages. The time per page is for `segment_chemical_structures` with mask expansion, in a process that has loaded the model.

Page streaming and batching change only how fast the work is done, not the results (on a CPU; see the GPU note
below).

- **PDF pages are read one at a time**, so the rendered pages are no longer all held in memory (1.6.0 rendered every
  page first, at about 26 MB per page). In our test, a 200-page patent PDF on TensorFlow 2.22 stayed below 4.8 GB,
  with the batch model and the 1,100 cut-outs it returned (334 MB) included. While the model looks at a page, the next
  page is rendered and the previous one is cut into structures.
- **Batching (TensorFlow 2.16 and newer):** `segment_chemical_structures_from_file` can send several pages to the model
  in one call, which makes the model about 15 to 35 % faster per page on CPU. It needs a second copy of the model (about
  10 s to build and 1.2 GB of memory, once per process), so a file is batched only where that pays: if it has 32 pages
  or more (this builds the batch model), or if it has at least `batch_size` pages and the batch model for that
  `batch_size` was built already in this process. So the first file of 32 pages or more in a process needs about
  1.2 GB more memory than a shorter one. `batch_size=4` is the default and `batch_size=1` turns it off. On
  TensorFlow 2.15 and older, and with `TF_USE_LEGACY_KERAS=1` (tf-keras), pages are never batched, so on
  TensorFlow 2.15 and older the results stay exactly those of 1.6.0.
  On a GPU, cuDNN may choose a different algorithm for a batch, so batched GPU results can differ slightly.
- **Threads on a server:** TensorFlow uses every CPU core by default. On a machine with 60 vCPUs, 16 threads per process were
  almost as fast as 60 with less than half of the CPU time, so several processes with about 16 threads each process more
  pages per minute. Set it before the model is loaded, for example
  `tf.config.threading.set_intra_op_parallelism_threads(16)`, or the environment variable `TF_NUM_INTRAOP_THREADS=16`.
  (On our 39 test pages, 4, 16 and 60 threads gave identical results; floating-point sums can in principle depend on
  the thread count.)
- **Memory in long-running processes:** in one process, repeated calls use more memory during the first few hundred
  calls, then stay flat. This comes from TensorFlow's thread pools; it is not a leak. In our test (the same page
  1,000 times, on a machine with 60 vCPUs, TensorFlow's default threads), the process grew by about 1.1 GB on
  TensorFlow 2.15 and 0.7 GB on TensorFlow 2.22, and then stayed flat. With 2 inter-op threads (and 4 or 16 intra-op
  threads) it grew by less than 100 MB, also on 39 different pages in turn. The inter-op threads matter most: 16
  intra-op threads with the default inter-op threads still grew by about 0.6 GB. So on a server, set both before the
  model is loaded, for example `tf.config.threading.set_inter_op_parallelism_threads(2)`, or the environment variable
  `TF_NUM_INTEROP_THREADS=2`. On our test page this did not make a page slower. On Linux, the glibc setting
  `MALLOC_MMAP_THRESHOLD_=1048576` (in the environment before Python starts) also cut the growth with the default
  threads, from 0.65 to 1.1 GB to about 0.2 GB after 300 calls.

```python
# A long PDF in a process that keeps the model: batching is used from the first long file on
segments, page_numbers = segment_chemical_structures_from_file(
    "long_document.pdf", return_page_numbers=True, batch_size=4
)
```

## Settings

Three detection settings can be changed with `set_inference_config()`. A setting that you do not give keeps its
current value.

```python
from decimer_segmentation import reset_model, set_inference_config

# Before the first segmentation:
set_inference_config(detection_min_confidence=0.9)

# Later, when a model is already loaded: drop it first; the next segmentation loads it with the new settings.
reset_model()
set_inference_config(detection_max_instances=200)
```

| Setting | Default | What it does |
|---|---|---|
| `post_nms_rois` | `500` | Region proposals kept after non-maximum suppression. It also sets the pre-NMS limit to six times this number (the default limit is 6000, so passing 500 gives a limit of 3000). |
| `detection_max_instances` | `100` | The most structures found on one page |
| `detection_min_confidence` | `0.75` | The lowest score a structure needs. The model has two classes (background and chemical structure) and keeps a box only if structure is the more likely one, so every score is at least 0.5: a value below 0.5 changes nothing. |

The settings are fixed in the model when it is loaded. If a model is already loaded, `set_inference_config()` logs a
warning and changes nothing: call `reset_model()` first. `reset_model()` keeps the settings as you left them (it does
not restore the defaults). The `--fast` option of the `decimer_segmentation` module's command line uses
`post_nms_rois=300`, `detection_max_instances=30` and `detection_min_confidence=0.7`.

## Reading PDFs

PDF pages are rendered at 300 DPI with [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (Apache-2.0 /
BSD-3-Clause), which is installed with `decimer-segmentation`, so a plain `pip install decimer-segmentation` reads PDFs.
No extra program is needed (Poppler is no longer used, and the `poppler_path` argument is ignored).

[PyMuPDF](https://pymupdf.readthedocs.io/) can be used instead. It is licensed under the AGPL-3.0 while this package is
MIT-licensed, so it is an optional extra that is never imported unless you ask for it:

```bash
pip install "decimer-segmentation[pdf]"
```

```python
segments = segment_chemical_structures_from_file("document.pdf", pdf_backend="pymupdf")  # default: "pdfium"
```

On the command line: `python3 segment_structures_in_document.py document.pdf --pdf-backend pymupdf` (`--pdf_backend` works too). Without PyMuPDF
installed, `pdf_backend="pymupdf"` raises an `ImportError` that tells you how to install it. Images (PNG, JPEG, ...) and
numpy arrays need neither reader.

## The model

The Mask R-CNN model is publicly available at
[doi.org/10.5281/zenodo.10663579](https://doi.org/10.5281/zenodo.10663579) (version 1.2.0 of the model, the one the
package downloads).

- **Architecture:** Mask R-CNN, for instance segmentation of chemical structure depictions
- **Training data:** diverse chemical literature from multiple publishers
- **Validation:** manual checks on publications from several publishers and time periods, modern PDFs and scanned
  historical pages, and pages of different image quality and layout

<img src="assets/readme/validation.svg" width="100%" alt="Column chart of the validation table below, from the 2021 paper.">

| Journal | Segments with complete structures | Structure depictions recognized | Segments with additional elements (lower is better) |
|---|---|---|---|
| Molecules | 99.5 % | 92.8 % | 12.6 % |
| Phytochemistry | 100.0 % | 86.3 % | 11.5 % |
| J. Nat. Prod. | 100.0 % | 92.7 % | 9.5 % |

The validation data and the analysis are in [`Validation/`](https://github.com/Kohulan/DECIMER-Image-Segmentation/tree/master/Validation).

## Upgrade notes

**Changed in 1.7.4:**

- Images that show one structure, cut from a page, keep their atom labels in most cases. The mask expansion joins
  labels to their bonds with a square kernel. Its size came from the image width only (1/185 of it: 13 px on a 300 dpi
  A4 page), so an 857 px wide cut of such a page got 4 px, and the box cut off labels such as NH, F or O at the edge
  of the drawing. Now the kernel is at least twice the width of the drawing's bonds, measured in the detected masks.
  On a full page the width still gives the larger kernel, so page results stay the same: on a 300 dpi A4 page this
  holds for bonds up to 6 px wide. A page at a lower resolution with thick bonds, or another small image, can get a
  slightly larger kernel: the test page at 150 dpi keeps its 5 boxes, each 1 px larger, and the caffeine example
  `Validation/Abstract1.png` (1427 px wide) gets 8 px instead of 7, with boxes 1 px larger. A label drawn more than
  about twice the bond width from its bond, or a generic (Markush) diagram with attachment marks far from the rest,
  can still be cut off in a small image. The old, deprecated `decimer_segmentation.complete_structure` module keeps
  the width rule.

**Changed in 1.7.3:**

- The weights download goes to a temporary file. The file gets the name `mask_rcnn_molecule.h5` only when it is complete
  and has Zenodo's checksum. Another process that loads the model at the same time, or a later run after a killed
  download, no longer reads a half-written file.
- A weights file that a killed download of 1.7.2 or older cut short is downloaded again. Only a file shorter than the
  weights is replaced: a complete file that does not load is kept, and the error is raised.
- `download_trained_weights(model_url, model_path)`: `model_path` is the folder of the weights file (before, the
  function ignored it and used the pystow folder). It skips the download if the file is there, returns the file's path
  and prints nothing; `verbose=0` hides the progress bar.
- pystow 0.5 or newer is needed.

**Changed in 1.7.2:**

- pip installs NumPy below 2.6. NumPy 2.6.0 breaks `import tensorflow` on TensorFlow 2.20 to 2.22.1, so a new install
  of 1.7.1 on Python 3.12 or newer did not import. The cap goes away when a TensorFlow that works with NumPy 2.6 is out.
- `import decimer_segmentation` no longer hides NumPy's `VisibleDeprecationWarning` in your whole program. Before, it
  added a warning filter that ignored this warning everywhere. The package's own code does not cause this warning, so it
  prints no new warnings.

**Changed in 1.7.1:**

- `import decimer_segmentation` keeps your own `TF_CPP_MIN_LOG_LEVEL` and `TF_CUDNN_USE_AUTOTUNE`. Before, it set them to
  `2` and `1` and overwrote your values. If you do not set `TF_CPP_MIN_LOG_LEVEL`, it is still `2`, as before. cuDNN
  autotuning is TensorFlow's own default.
- `import decimer_segmentation` no longer calls `logging.basicConfig()`. Your application's logging setup now works even
  if it runs after the import. Without a logging setup, the package's info lines ("Warming up model...") are not shown;
  warnings still are, as the message text only. The command line prints its progress as before.

**Changed in 1.7.0 (upgrading needs no code change, unless you call `set_inference_config()`: see below):**

- TensorFlow 2.12 to 2.22 are supported, with Keras 2 and with Keras 3, and so are NumPy 2, OpenCV 5 and Python 3.12 to
  3.14. The functions and their results are the same as in 1.6.0 (one keyword argument is new, see below): on TensorFlow 2.12 to 2.15 the
  predictions are identical, and on newer TensorFlow the same boxes and cut-outs were found on the reference pages.
- `import decimer_segmentation` no longer imports the old mask expansion (`decimer_segmentation.complete_structure`),
  so it no longer imports matplotlib and scikit-image. The old names at package level (`complete_structure_mask`,
  `binarize_image`, `expand_masks`, ...) still work, but give a `DeprecationWarning`: they will be removed. The
  pipeline uses `decimer_segmentation.optimized_complete_structure`.
- `numba`, `IPython` and `requests` are no longer installed with the package; it never used them. Install them yourself
  if your own code needs them.
- Faster, with the same results: masks are kept at the size of their structure instead of the whole page, PDF pages are
  read one at a time, and for files the stages overlap. Long files can be batched on TensorFlow 2.16 and newer (see
  [Speed](#speed)). `segment_chemical_structures_from_file` has a new keyword argument, `batch_size`.
- `set_inference_config()` changes only the settings you give it. Before, a setting you left out went to the function's
  own default (50 detections, confidence 0.7 and a pre-NMS limit of 3000), not to the package default (100, 0.75 and
  6000): `set_inference_config(detection_min_confidence=0.5)` also cut dense pages to 50 structures. If your code relied
  on the old values, pass them: `set_inference_config(500, 50, 0.7)` gives the old 500 / 50 / 0.7 and a pre-NMS limit of
  3000. `--fast` keeps its settings.
- `import decimer_segmentation` no longer sets `TF_ENABLE_ONEDNN_OPTS=1` (1.6.0 did). TensorFlow turns its oneDNN
  kernels on only for CPUs where they help, and your own `TF_ENABLE_ONEDNN_OPTS=0` is kept. Forced on, TensorFlow 2.22
  used oneDNN's slow reference convolutions on CPUs without AVX-512, so the first page took many minutes. Where
  TensorFlow turns oneDNN on by itself, nothing changes.

**Changed in 1.6.0:**

- PDFs are read with pypdfium2 instead of PyMuPDF, which is no longer installed with the package. The two readers draw the
  same pages with slightly different anti-aliasing, so a few bounding boxes can differ by some pixels, or include a dashed
  frame that the other reader leaves out; `pdf_backend="pymupdf"` renders the pages as 1.5.x did. Pages are rendered one
  after the other, because neither reader is thread-safe.
- The model is downloaded and loaded on first use instead of at import, so `set_inference_config()` and the command-line
  `--fast` flag now take effect (before, the model was already loaded when they ran). With `--fast`,
  `DETECTION_MIN_CONFIDENCE` is 0.7 instead of 0.75; the default mode is unchanged.

The full history is in the [changelog](https://github.com/Kohulan/DECIMER-Image-Segmentation/blob/master/CHANGELOG.md).

<details>
<summary><b>Notes for Windows users</b></summary>

1. **Use the Anaconda PowerShell Prompt.** Run all commands in the Anaconda PowerShell Prompt (not the regular Command
   Prompt or PowerShell).
2. **PDF support.** No extra program is needed on Windows either (see [Reading PDFs](#reading-pdfs)).
3. **GPU support.** Make sure that the CUDA Toolkit is installed, the cuDNN libraries are configured and the GPU drivers
   are compatible.

</details>

## Citation

If DECIMER Segmentation contributes to your research, please cite:

```bibtex
@article{Rajan2021,
  author = {Rajan, Kohulan and Brinkhaus, Henning Otto and Sorokina, Maria and Zielesny, Achim and Steinbeck, Christoph},
  title = {DECIMER-Segmentation: Automated extraction of chemical structure depictions from scientific literature},
  journal = {Journal of Cheminformatics},
  year = {2021},
  volume = {13},
  number = {20},
  doi = {10.1186/s13321-021-00496-1}
}
```

Rajan, K., Brinkhaus, H.O., Sorokina, M. et al. *DECIMER-Segmentation: Automated extraction of chemical structure
depictions from scientific literature.* J Cheminform **13**, 20 (2021). https://doi.org/10.1186/s13321-021-00496-1

## The DECIMER family

<p align="center">
  <a href="https://decimer.ai"><img src="https://github.com/Kohulan/DECIMER-Image_Transformer/blob/master/DECIMER_V2.png?raw=true" width="600" alt="The DECIMER.ai web application"></a>
</p>

<p align="center"><b><a href="https://decimer.ai">Try DECIMER.ai</a></b>, the web application.</p>

DECIMER Segmentation is part of a complete chemical structure recognition pipeline:

1. **[DECIMER Segmentation](https://github.com/Kohulan/DECIMER-Image-Segmentation)** (this repository) extracts
   chemical structures from documents.
2. **[DECIMER Image Transformer](https://github.com/Kohulan/DECIMER-Image_Transformer)** converts structure images to
   SMILES strings.
3. **[MARCUS](https://marcus.decimer.ai/)**: Molecular Annotation and Recognition for Curating Unravelled Structures.

## Research group

<p align="center">
  <a href="https://cheminf.uni-jena.de"><img src="https://github.com/Kohulan/DECIMER-Image-to-SMILES/blob/master/assets/CheminfGit.png?raw=true" width="400" alt="Cheminformatics Group"></a>
</p>

<p align="center">
  Maintained by <a href="https://www.kohulanr.com/#">Kohulan</a> @ Steinbeck Group<br>
  <b><a href="https://cheminf.uni-jena.de">Natural Products Cheminformatics Research Group</a></b><br>
  Institute for Inorganic and Analytical Chemistry<br>
  Friedrich Schiller University Jena, Germany
</p>

**Acknowledgements.** This project would not be possible without the support of the community and funding
organizations: all our contributors, who helped improve the code; the users who give feedback and report issues; and
the open-source projects we build on, TensorFlow and Mask R-CNN.

## Star history

<p align="center">
  <a href="https://star-history.com/#Kohulan/DECIMER-Image-Segmentation&Date"><img src="https://api.star-history.com/svg?repos=Kohulan/DECIMER-Image-Segmentation&type=Date" alt="Star history chart"></a>
</p>

## Contributing

We welcome contributions! Please feel free to submit a pull request.
**[Report a bug](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues)** ·
**[Request a feature](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues)** ·
**[Star this repo](https://github.com/Kohulan/DECIMER-Image-Segmentation)**

<p align="center">
  <sub>Made with <img src="assets/readme/coffee.svg" width="20" height="20" alt="coffee"> by <a href="https://www.kohulanr.com">Kohulan.R</a><br>
  © 2021–2026 Kohulan @ Steinbeck Lab, Friedrich Schiller University Jena<br>
  Advancing Open Science in Chemistry · Digitizing Chemical Knowledge · Powered by Deep Learning</sub>
</p>
