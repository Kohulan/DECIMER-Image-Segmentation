# Design: TensorFlow 2.22 support without breaking working setups, plus fixes

Date: 2026-12-08. Branch: `feat/tensorflow-upgrade`. Status: draft for approval.

## 0. Decisions at a glance

Owner decisions (2026-12-08):

1. "Upgrade everything but it shouldn't break any working systems": one release for TF 2.12 to
   2.22, with the same API and the same prediction.
2. Approach A: one code base for Keras 2 and Keras 3 (section 4).
3. Upgrade and fixes in one release (section 6).
4. TensorFlow capped at the newest tested version: `tensorflow>=2.12.0,<2.23`.
5. The old package-level mask names keep their old behaviour, load lazily and warn (6.1).
6. Remove `numba`, `IPython` and `requests` from the dependencies.
7. "Same results" means the same prediction on the same machine. On CI machines, box edges may
   differ by up to 2 px.
8. Speed is the next project, after this upgrade: same results only, fast on CPU, servers and GPU
   (section 10).

My calls (the owner can overrule them):

- One wrapper path for both Keras versions, with a fallback (5.3).
- Version 1.7.0 set by hand, as was done for 1.6.0 (5.6).
- Delete the dead `release_please.yml` (6.5).
- The guard against the Keras 3 unrolling bug counts graph operations, not seconds (7).
- CI installs the setups with pip, not tox (5.7).
- `numpy>=1.22` as the minimum, and one TensorFlow line without the macOS branch (5.6).

## 1. Intent

DECIMER Segmentation 1.6.0 needs `tensorflow<=2.15.1`. That TensorFlow has no wheels for Python 3.12
or newer, and it holds NumPy below 2 and OpenCV at 4.x. People on a current Python cannot install the
package, and anyone who wants TensorFlow 2.16 or newer (Keras 3) cannot use it.

The owner's words: "upgrade everything but it shouldn't break any working systems."

So one release must:

- run on the newest stack (TensorFlow 2.22, Keras 3, NumPy 2, OpenCV 5, Python up to 3.14), and
- keep every setup that works today working, with the same results. Example: MARCUS
  (the MARCUS repository), whose TensorFlow image runs Python 3.11, TensorFlow 2.15.1, Keras 2.15,
  NumPy 1.24.3 and OpenCV 4.11.

The owner also chose to fix, in the same release, the problems that the code analysis found
(section 6).

## 2. Goals, non-goals, anti-goals

Goals

1. One release that installs and runs on TensorFlow 2.12 to 2.22, which means Keras 2 (TF ≤ 2.15) and
   Keras 3 (TF ≥ 2.16, every Keras from 3.0.0). It also supports Python 3.10 to 3.14 (where
   TensorFlow has wheels), NumPy 1.x and 2.x, and OpenCV 4 and 5.
2. The public API does not change: the same functions, the same arguments, the same return shapes,
   and the same package-level names (section 6.1).
3. The same prediction, compared on the same machine on CPU (owner decision):
   - On TensorFlow 2.15.1 the results are bit-identical to 1.6.0: boxes, scores, masks and segment
     pixels.
   - On TensorFlow 2.22 the boxes and segment pixels are identical on the reference pages (section 8).
     The raw model scores may differ by float noise (≤ 1e-5).
   - On other machines (CI), the same structures are found and box edges stay within 2 px
     (section 7).
4. The fixes in section 6.

Non-goals

- A new or retrained model, or another model format. The weights stay
  `mask_rcnn_molecule.h5`, Zenodo record 10663579 (v1.2.0).
- Training on Keras 3. `MaskRCNN` has no `train()` method. The training graph, the losses,
  `DetectionTargetLayer` and `utils.Dataset` cannot be reached from the package. They stay as they
  are (Keras 2 only), with a comment that says so.
- Changes in MARCUS or in DECIMER OCSR (`decimer`). Section 9 lists what MARCUS needs when it moves
  its pin.
- Changes to the default inference settings, including `set_inference_config()` defaults and the
  `--fast` values.
- Speed work beyond "not slower" (section 10: the next project, owner-approved order).

Anti-goals: the upgrade fails if any of these happen, even if it "works".

- pip changes the TensorFlow version that a user has installed. For this reason the package adds no
  `tf-keras` dependency: each `tf-keras` release requires one TensorFlow minor version, for example
  `tf-keras` 2.22.0 requires `tensorflow>=2.22,<2.23`.
- Any result changes on TensorFlow ≤ 2.15, compared on the same machine.
- The new code is more than 5 % slower than 1.6.0 on the same TensorFlow (section 8, item 5).
- The first model call on Keras 3 becomes much slower than on Keras 2. Without the fix in 5.3, it
  takes 70 s instead of 6 s on CPU.
- The package sets process-wide switches that change the user's other TensorFlow code, such as
  `TF_USE_LEGACY_KERAS`. The existing `TF_CUDNN_USE_AUTOTUNE`, `TF_ENABLE_ONEDNN_OPTS`,
  `TF_CPP_MIN_LOG_LEVEL` and `configure_gpu(memory_growth=True)` stay as they are, because MARCUS
  works around the last one.

## 3. Constraints (measured)

| Fact | Evidence |
|---|---|
| TF ≤ 2.15 ships Keras 2; TF ≥ 2.16 ships Keras 3 (`keras>=3.0.0`) | TF 2.16.1 metadata on PyPI |
| TF 2.16 and 2.17 require `numpy<2` | TF 2.16.1 metadata |
| TF 2.22.0: Python 3.10–3.14 wheels (Linux x86_64/aarch64, macOS arm64, Windows), `numpy>=1.26`, `keras>=3.12` | PyPI |
| OpenCV 5 (`opencv-python` 5.1.0.95 is the newest) returns `HoughLinesP` as (N, 4); OpenCV 4 as (N, 1, 4). The current code crashes on OpenCV 5 at `optimized_complete_structure.py:252` | run in both setups |
| `import decimer_segmentation` fails on NumPy 2: `np.VisibleDeprecationWarning` at `optimized_complete_structure.py:20` | run on NumPy 2.4 and 2.5 |
| `from tensorflow.python.keras.saving import hdf5_format` (`mrcnn/model.py:1117`) still imports on TF 2.22, but cannot fill Keras 3 layers (`NotImplementedError`) | run on TF 2.22 |
| `keras_model.load_weights(path, by_name=True)` loads a legacy `.h5` by layer name in Keras 2 and in every Keras 3 from 3.0.0 | Keras 3.0.0, 3.0.5, 3.1.0, 3.3.3 and 3.16.0 source; run on TF 2.15.1 and 2.22 |
| Keras 3 `TimeDistributed` unrolls a Python loop over a static time axis: 500 ROIs in the class head and 100 in the mask head, 11 layers. The first `predict_on_batch` takes 69–70 s on CPU (TF 2.15.1: 5.7 s). XLA is not the cause: `jit_compile` is already False. | measured |
| The model's layer names must stay the same, because the weights load by layer name | `load_weights(..., by_name=True)` |
| MARCUS installs commit `d0045d9` (1.5.1) with `--no-deps`; its TF image also runs `decimer` 2.8.x (DECIMER OCSR), which allows `tensorflow<=2.20.0` | `backend/docker/Dockerfile.tf`, PyPI |

## 4. Approaches

- **A. One code base for Keras 2 and Keras 3 (chosen by the owner).** Four small code changes
  (section 5), no new dependency, same model file. A throwaway probe shows that it works: all 157 tests
  pass on TF 2.22, and the reference pages give the same boxes and cut-outs (section 8).
- **B. Convert the model to a TensorFlow SavedModel** and load it without Keras. Rejected: it needs a
  new Zenodo upload, a new 270 MB download for every user and a new baked file in MARCUS, and the
  loading code is new.
- **C. `tf-keras` (Keras 2) on TF ≥ 2.16.** Rejected: `tf-keras` requires one TensorFlow minor version,
  so pip would change users' TensorFlow (an anti-goal). It also does not remove the need for the
  NumPy and OpenCV fixes.

## 5. The upgrade (decided)

5.1 **NumPy 2.** Make `warnings.filterwarnings(... VisibleDeprecationWarning)` in
`optimized_complete_structure.py` work on both NumPy versions:
`getattr(np, "exceptions", np).VisibleDeprecationWarning` (`np.exceptions` exists from NumPy 1.25),
or remove the filter. Both work; the builder chooses.

5.2 **OpenCV 5.** Read `cv2.HoughLinesP` output as `lines.reshape(-1, 4)` in
`optimized_complete_structure.py` and in `complete_structure.py` (the old module stays usable,
section 6.1).

5.3 **Keras 3 `TimeDistributed`.** Add a package-own layer in `mrcnn/model.py`, for example
`TimeDistributed`, that:

- reshapes `(batch, rois, ...)` to `(batch * rois, ...)`,
- calls the wrapped layer once, passing `training` through, and
- reshapes back, keeping the static ROI count when it is known.

Use it in place of all 11 `KL.TimeDistributed(...)` calls, with the same `name=` values, on both Keras
versions. Probe numbers:

- TF 2.22: first call 5.7 s (it was 70 s without the wrapper).
- TF 2.15.1: bit-identical to 1.6.0 on all 39 reference pages (section 8).
- Speed: the same as 1.6.0 on TF 2.15.1, and faster on TF 2.22. Two alternating rounds each, on 4
  pages × 3 calls, with other people's jobs running on the machine:

| Setup | Start-up (import, build, load, warm-up) | `detect()` mean |
|---|---|---|
| 1.6.0, TF 2.15.1 | 15.2 / 16.0 s | 2.72 / 2.80 s |
| probe, TF 2.15.1 | 15.8 / 15.4 s | 2.80 / 2.83 s |
| probe, TF 2.22.0 | 14.6 / 13.8 s | 2.54 / 2.47 s |

One code path for both Keras versions (my call). Fall back to `KL.TimeDistributed` on Keras 2, and
use the new layer only on Keras 3, if either of these happens:

- the final check in section 8 shows any difference on TF ≤ 2.15, or
- the final check shows the new code more than 5 % slower than 1.6.0 on TF 2.15.1.

5.4 **Weight loading.** `MaskRCNN.load_weights()` calls the public
`self.keras_model.load_weights(filepath, by_name=by_name)`, and drops the `tensorflow.python.keras`
import. The `exclude` argument keeps working: save the weights of the excluded layers, load, then put
them back. The pipeline does not use `exclude`, but it is public.

On TF 2.15.1 the probe's public loader gave bit-identical results on all 39 reference pages.

5.5 **Keras 2-only helpers in the inference path.** `K.squeeze` (`pool_squeeze`), `K.int_shape` and the
`Lambda` layers work on Keras 3 as they are (the probe built and ran the model). The builder changes
them only if a test shows a need.

5.6 **Packaging.** In `setup.py` and `requirements.txt`:

- One TensorFlow requirement: `tensorflow>=2.12.0,<2.23`. The cap is the newest tested minor
  version; it goes up after CI passes on a new TensorFlow (owner decision). Drop the
  `platform.processor()` branch: it runs when the wheel is built (on Ubuntu in CI), so macOS users
  never got the macOS line anyway.
- Remove `numba`, `IPython` and `requests` (owner decision). The package never imports them. pystow
  brings its own `requests`.
- Give `numpy` a real minimum, for example `numpy>=1.22` (the old `>=1.2.0` means nothing).
  TensorFlow sets the real limits.
- Exclude the tests: `find_packages(exclude=["tests", "tests.*"])` (section 6.2).
- Classifiers for Python 3.10–3.14; `python_requires=">=3.10"` stays.
- Keep `opencv-python`, `scikit-image`, `matplotlib`, `scipy`, `pillow`, `pystow` and
  `pypdfium2>=4.30.0,<6`. Keep the `pdf` extra.
- Version 1.7.0, set by hand in `setup.py`, `decimer_segmentation/__init__.py` (`__version__`) and
  `CITATION.cff`, in the last commit before the pull request is merged. This is what commit `0b604aa`
  did for 1.6.0 (my call). Reason: the release-please job (`package-name: release-please-action`)
  does not update `__version__`, and for 1.5.0 and 1.6.0 its release commit changed only
  `CHANGELOG.md`. The release-please job stays as it is.

5.7 **CI** (`.github/workflows/check_errors_and_test.yml`): a matrix that installs each setup with pip
and runs the whole test suite, including the tests that need the model. Use `actions/checkout@v4` and
`actions/setup-python@v5`.

| Job | Python | TensorFlow | Keras | Why |
|---|---|---|---|---|
| lowest | 3.10 | 2.12.* | 2.12 | lowest supported |
| keras2-last | 3.11 | 2.15.1 | 2.15 | last Keras 2, MARCUS's stack |
| keras3-first | 3.11 | 2.16.* | 3.0.* | oldest Keras 3 allowed by TF 2.16 |
| decimer-cap | 3.12 | 2.20.* | as resolved | highest TF that `decimer` (DECIMER OCSR) allows; MARCUS's likely next step |
| newest | 3.13 | 2.22.* | newest | NumPy 2, OpenCV 5 |

- Cache the weights (`actions/cache`, keyed on the Zenodo record and file checksum,
  `PYSTOW_HOME` set), so each job does not download 270 MB.
- Keep the flake8 lint and the release-please job.
- `tox.ini` stays for local use. CI no longer goes through tox, because tox cannot pin the setups in
  the matrix.

## 6. Fixes (decided)

6.1 **Old mask code hides the new one** (owner decision: keep old behaviour, warn).

Today `decimer_segmentation/__init__.py:20` runs `from .complete_structure import *`. That puts 17
package-level names on the old module:

`binarize_image`, `binary_dilation`, `binary_erosion`, `complete_structure_mask`,
`detect_horizontal_and_vertical_lines`, `detect_lines`, `expand_masks`, `expansion_coordination`,
`filter_duplicate_masks`, `find_equidistant_points`, `get_seeds`, `itertools`, `label`, `plot_it`,
`plt`, `rgb2gray`, `threshold_otsu`

The pipeline itself uses `optimized_complete_structure`. The new behaviour:

- `import decimer_segmentation` no longer imports `complete_structure`, so matplotlib and
  scikit-image are not imported at package import.
- The 17 names resolve lazily, through the package `__getattr__`, to the same objects as today. A
  `DeprecationWarning` says that they will go away and that the pipeline uses
  `optimized_complete_structure`.
- `import decimer_segmentation.complete_structure` keeps working and warns.
- Trap: `from .decimer_segmentation import *` also exports `complete_structure_mask` (the new one),
  because `decimer_segmentation.py` has no `__all__`. The package must still give the old one for that
  name, as today.
- Rule for the builder: every public name that `import decimer_segmentation` gives in 1.6.0 resolves
  to the same object (or the same function from the same module) after the change. A test pins the
  59 names (section 7).

6.2 **The wheel ships a top-level `tests` package**: fixed in 5.6.

6.3 **Weak tests:**

- `tests/test_mask_expansion.py:40` and `:50` compare two booleans
  (`expected.all() == actual.all()`): compare the arrays.
- `test_get_seeds` loops over an empty list: give it real expected seeds.
- `test_full_pipeline_empty_image` catches every error, and `test_segment_synthetic_image` passes on
  any error message that contains "model" or "weight": mark both `requires_model` and assert the
  result.
- The skipped benchmark imports `decimer_segmentation.mask_expansion`, which does not exist: point it
  to `optimized_complete_structure`.
- No test uses the `requires_model` marker today: the model tests use it, and the conftest skip
  works.

6.4 **Stale text:**

- `decimer_segmentation/decimer_segmentation.py:11`: the header says the maximum number of
  detections went from 100 to 50, but the code keeps 100. Correct the comment; the values do not
  change.
- README: the CLI writes to `<input>_output/segments`, not `your_document/`. The model DOI is
  10.5281/zenodo.10663579 (v1.2.0), not 10142866 (v1.1.0). Add the supported TensorFlow and Python
  range and a short "upgrading" note.
- Notebook `DECIMER_Segmentation_notebook.ipynb`:
  - It imports `pymupdf`, which is optional since 1.6.0. Use the package's own PDF reading
    (`segment_chemical_structures_from_file`, or pypdfium2).
  - It passes RGB arrays where the function expects BGR. Pass BGR.
  - Clear the outputs that show the old code.
- `CITATION.cff`: version 1.7.0 (5.6), the release date, and the URL
  (`https://github.com/Kohulan/DECIMER-Image-Segmentation`).
- `mrcnn/utils.py:26` `COCO_MODEL_URL`: add a comment. It is the COCO base weights for training
  (Zenodo 18412030, "DECIMER-Segmentation-COCO model"), not the inference model, and nothing in the
  package calls it.
- `CHANGELOG.md` belongs to release-please: no hand edits.

6.5 **Dead workflow**: `.github/workflows/release_please.yml` listens on `main`, and the branch is
`master`, so it never runs. The real release-please job is in `check_errors_and_test.yml`. Delete
the file (my call; it changes nothing that runs).

## 7. Tests to add

- **Golden boxes** (`requires_model`): boxes from page 1 of `Validation/test_page.pdf` and from the
  caffeine page `Validation/Abstract1.png` (alpha on white, as `tests/test_detect_forward_pass.py`
  builds it), with and without expansion.
  - Feed the test a pre-rendered page image that is committed with it (the PNG is about 0.7 MB; a
    lossless smaller crop is fine). Do not render the PDF in each job: pypdfium2 version differences
    would then mix into a model check.
  - Keep the boxes in a small JSON file in `tests/`, made with 1.6.0 on TF 2.15.1 on the reference
    machine.
  - In every CI job, each page must give the same number of structures, and every box edge must lie
    within 2 px of the stored box (owner decision: the CI machines have other CPUs, and rounding can
    move an edge).
  - The exact, pixel-for-pixel check is the same-machine comparison in section 8, item 2.
  - GPU results are not held to pixel-exact, because `TF_CUDNN_USE_AUTOTUNE=1` already makes 1.6.0
    vary from run to run on GPU.
- **Weights all load:** every layer of the inference model that has weights matches a layer in the
  `.h5` file, with the same shapes. The test reads the file's `layer_names` and the per-layer weight
  shapes. This catches a renamed layer that by-name loading would skip without an error.
- **OpenCV line shapes:** `_detect_hough_lines` (and the old `detect_lines`) work when
  `cv2.HoughLinesP` returns (N, 1, 4), (N, 4) or `None` (monkeypatched).
- **`TimeDistributed` wrapper:** the output shape and values equal `KL.TimeDistributed` on small
  random inputs (Conv2D, BatchNorm in inference mode, Dense), on the installed Keras.
- **Old mask code end to end:** the old `complete_structure.complete_structure_mask` gives the same
  masks as in 1.6.0 on a fixed page and mask set, stored with the test. Today its only test is
  `test_complete_structure_mask(): pass`, and the owner chose to keep it working.
- **Package names:** the 59 public names of 1.6.0 (a list in the test) still resolve, the 17 old ones
  to `complete_structure`, with a `DeprecationWarning`. `import decimer_segmentation` imports neither
  `matplotlib` nor `skimage`, checked in a subprocess like
  `test_the_package_never_imports_pymupdf_unless_asked_to`.
- **The graph does not grow with the ROI count** (`slow`; no weights needed): the traced inference
  graph has the same number of operations with the default 500/100 ROIs as with 50/10. Keras 3's own
  `TimeDistributed` unrolls the ROI axis: 55058 against 9248 operations on TF 2.22, and a first call
  of about 70 s. With the package's wrapper both give 4316 (2997 on TF 2.15). This replaced a timing
  alarm (first call under 10, then 20 times a later call), which failed without a bug on a loaded
  machine (ratio 11.9); a count of operations does not depend on the load (owner decision).

## 8. Verification

Owner-visible acceptance, measured and reported in the pull request:

1. CI green in all five jobs of 5.7.
2. **39 reference pages, same machine, CPU** (owner decision: "same results" means the same
   prediction on the same machine). The pages: `Validation/test_page.pdf` p1,
   `Validation/KR102075885B1.pdf` p10–30, the first 8 pages of `molecules-25-01124-v2.pdf` and
   `molecules-25-01152-v2.pdf` (from `Validation/molecules_validation_data.tar.gz`), and
   `Validation/Abstract1.png`. The pages are rendered once and fed as PNG to every setup.
   - TF 2.15.1: bit-identical to 1.6.0.
   - TF 2.22: same boxes and segment pixels.
   - Probe results so far:
     - Public loader on TF 2.15.1: 39/39 identical, score difference 0.
     - Wrapper and loader on TF 2.22: 39/39 same boxes and cut-outs. Raw masks differ by 1–4 pixels
       on 8 pages, out of 0.3–2.4 million mask pixels, which the mask expansion removes. Score
       difference ≤ 2.3e-6.
     - Wrapper and loader on TF 2.15.1: 39/39 bit-identical (raw masks too), score difference 0.
     - Other setups, final probe code (all 4 changes), on 10 of the 39 pages: `test_page` p1,
       `KR102075885B1` p10, p12, p16, p19 and p25, `molecules-25-01124-v2` p2 and p5,
       `molecules-25-01152-v2` p3, and `Abstract1`. With and without expansion:
       - TF 2.12.1 (Python 3.10, Keras 2.12, NumPy 1.24.3): bit-identical to 1.6.0 run on TF 2.12.1
         (raw masks too, score difference 0), and to 1.6.0 on TF 2.15.1.
       - TF 2.16.2 with Keras 3.0.5 (the oldest Keras 3): same boxes and cut-outs as 1.6.0 on
         TF 2.15.1. Score difference ≤ 1.3e-6; raw masks differ on 5 of 10 pages.
       - TF 2.20.0 (Python 3.12, Keras 3.16, NumPy 2.5.5, OpenCV 5.1): same boxes and cut-outs.
         Score difference ≤ 1.3e-6; raw masks differ on 6 of 10 pages.
     - The full test suite on the final probe code: 157 passed, 2 skipped, on TF 2.12.1, 2.15.1,
       2.16.2 (Keras 3.0.5), 2.20.0 and 2.22.0.
     - `expand=False` (boxes and cut-outs), TF 2.15.1 and TF 2.22: 39/39 identical to 1.6.0. The
       raw mask pixels that differ on TF 2.22 (19 in all) all lie on pure white page pixels, and a cut-out paints
       everything outside the mask white, so the cut-out does not change.
3. **MARCUS check, without MARCUS:** `backend/tests/fixtures/pdfs/synth_015.pdf`, rendered with
   PyMuPDF at 300 DPI as RGB and passed as MARCUS passes it. Expect 3 structures on each of the 5
   pages, as v1. Probe: passes on TF 2.12.1, 2.15.1, 2.16.2, 2.20.0 and 2.22.0, with boxes identical
   to 1.6.0 in every setup.
4. **Memory:** over repeated `detect()` calls on one 300 DPI page (`test_page.pdf` p1), RSS grows no
   more on TF 2.22 than with 1.6.0 on TF 2.15.1. The growth is not new. Probe measurements (RSS
   after warm-up, then the growth):
   - 1.6.0, TF 2.15.1: +1017 MB after 100 calls, still rising.
   - 1.6.0, TF 2.15.1, `MALLOC_MMAP_THRESHOLD_=1048576`: +185 MB after 100 calls. So most of the
     growth is glibc keeping freed memory from the full-page mask arrays (about 9 MB each, several
     per call). The remaining +185 MB is not explained yet; it may be a small leak or other caching.
   - Probe, TF 2.15.1: +873 MB after 100 calls.
   - Probe, TF 2.22: +485 MB after 100 calls, levelling off (+576 MB after 200, +619 MB after 300).

   The fix is in the speed project (section 10: box-sized masks).
5. **Speed, same machine, nothing else of ours running:**
   - On TF 2.15.1 the new code is at most 5 % slower than 1.6.0, in start-up and in the mean
     `detect()` time. Use at least 3 alternating rounds; the probe numbers are in 5.3.
   - On TF 2.22 the new code is not slower than 1.6.0 on TF 2.15.1.

The scripts used for items 2 to 5, and the 1.6.0 reference run (1.2 MB), are in
`docs/design/2026-12-08-tensorflow-upgrade-tools/`. Their README says how to run them.
The builder may turn them into a `scripts/` tool.

Not tested: nothing ran on a GPU. The owner listed GPU machines as a target, and MARCUS has a CUDA
image variant. GPU results are not held to pixel-exact (section 7). The plan includes a GPU smoke
run if a GPU machine is available; otherwise the pull request says it was not run on a GPU.

## 9. Notes for MARCUS (not part of this work)

- Nothing changes for MARCUS until it moves its pin (`d0045d9`, `--no-deps`).
- When it moves to this release on TF 2.15.1, its results stay the same. But since 1.6.0 the model
  loads on first use. `DecimerSegmenter.load()` must call `decimer_segmentation.get_model()` to
  keep loading at worker start, and `MARCUS_SEG_VERSION` changes with the pin, which is expected.
- MARCUS can move above TF 2.20 only when `decimer` (DECIMER OCSR) allows it.

## 10. Next project: speed (its own design, after this upgrade is done)

The owner asked to "optimize the codebase and make the whole thing run as fast as possible". The
owner's rules:

- The results stay identical: the same boxes and the same segment pixels. Check this on the 39
  reference pages and on the MARCUS check (section 8).
- Fast everywhere: CPU with one file per run (start-up plus time per page), servers with many pages
  (pages per minute, memory), and GPU machines.
- The speed project starts from the upgraded code. It may ship in the same release.

This upgrade must not make anything slower (the anti-goal in section 2). Beyond that, it does not
optimize.

What a first profile shows (TF 2.15.1, CPU, 1.6.0 code, measured while another job ran, so read
the proportions, not the seconds):

| Page | Total | `predict_on_batch` (the network) | `complete_structure_mask` | `unmold_detections` |
|---|---|---|---|---|
| `KR102075885B1` p12, 65 detections, 23 segments | 19.6 s | 1.6 s | 10.3 s (7.5 s mask growing, 1.1 s line masks, 0.8 s de-duplication) | 6.4 s (`unmold_mask` itself 0.04 s) |
| `test_page.pdf` p1, 5 segments | 4.0 s | 1.4 s | 2.3 s (1.5 s horizontal and vertical line detection) | 0.1 s |
| `molecules-25-01124-v2` p2, 0 detections | 1.5 s | 1.4 s | – | – |

Leads for that design (not yet measured one by one):

- Keep masks box-sized instead of full-page `(H, W, N)` arrays. Today `np.stack(full_masks,
  axis=-1)` copies about 565 MB on the 65-detection page. The full-page arrays are also what makes
  the memory of a long-running process grow (section 8, item 4).
- Label the connected components once per page, not once per mask, in `_flood_fill_from_seeds`.
  Then de-duplicate on label sets instead of hashing full-page masks.
- Faster line masks with the same output.
- Batch pages per model call on GPU (`IMAGES_PER_GPU`). Run post-processing on one page while the
  model runs on the next.
- Render and segment PDFs one page at a time. Today all pages are held in memory: about 26 MB per
  A4 page at 300 DPI, so a 300-page PDF needs about 7.8 GB.
- Start-up: import (about 3 s), model build (about 3–6 s) and warm-up (about 6 s).

## 11. Other follow-ups (not in this release)

- Decide the channel order that the model expects. Files reach it as BGR, MARCUS and the notebook
  send RGB, and `MEAN_PIXEL` is in RGB order. On black-and-white pages this makes almost no
  difference.

## 12. Left to the builder

The code structure of the wrapper and the lazy names, test file names, the CI YAML, the README
wording, the exact `numpy` minimum, and whether the reference scripts go into the repo.
