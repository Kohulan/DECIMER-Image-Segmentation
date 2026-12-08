# TensorFlow 2.12–2.22 Support Implementation Plan

Work through the tasks in order. Each step is a checkbox (`- [ ]`).

**Goal:** One release (1.7.0) of `decimer-segmentation` that runs on TensorFlow 2.12 to 2.22 (Keras 2 and Keras 3, NumPy 1 and 2, OpenCV 4 and 5, Python 3.10–3.14), with the same API and the same prediction as 1.6.0, plus the fixes from the code analysis.

**Architecture:** One code base for both Keras versions. There are four code changes: a NumPy 2-safe warning filter, an OpenCV 5-safe reading of `cv2.HoughLinesP`, the public `load_weights(..., by_name=True)`, and a package-own `TimeDistributed` that folds the ROI axis into the batch axis. Characterization tests made with 1.6.0 pin the prediction before any code changes. CI runs a matrix of five TensorFlow setups.

**Tech Stack:** Python, TensorFlow/Keras (2 and 3), NumPy, OpenCV, pytest, setuptools, GitHub Actions, uv (local setups).

**Spec:** `docs/design/2026-12-08-tensorflow-upgrade.md`. Read it first. Section numbers below (§) refer to it.

## Global Constraints

- TensorFlow requirement, every platform: `tensorflow>=2.12.0,<2.23`.
- `numpy>=1.22`; `pypdfium2>=4.30.0,<6` stays; the `pdf` extra (`PyMuPDF`) stays; `python_requires=">=3.10"`.
- Remove `numba`, `IPython` and `requests` from `install_requires` and `requirements.txt`. Add no `tf-keras` dependency.
- Model weights stay `mask_rcnn_molecule.h5`, Zenodo record 10663579. sha256:
  `329120facb69e88add819a3216db0fbfef57e9a37d6b6db0f6149819a11d46a5`.
- The public API stays the same: function names, arguments, return shapes, and the 59 package-level names (Task 1).
- Same prediction (§2 goal 3):
  - TF ≤ 2.15 on the same machine: bit-identical to 1.6.0.
  - TF ≥ 2.16 on the same machine: same boxes and cut-outs.
  - CI machines: same counts, box edges within 2 px.
- No result or default may change: `InferenceConfig`, `set_inference_config()` defaults, the `--fast` values, the env vars set at import (`TF_CUDNN_USE_AUTOTUNE`, `TF_ENABLE_ONEDNN_OPTS`, `TF_CPP_MIN_LOG_LEVEL`), and `configure_gpu(memory_growth=True)` at import.
- The package never sets `TF_USE_LEGACY_KERAS`.
- Keras layer names in `mrcnn/model.py` must not change: the weights load by name.
- Not slower: at most 5 % slower than 1.6.0 on TF 2.15.1, in start-up and in mean `detect()` time (§8 item 5).
- Commits:
  - Author `Kohulan Rajan <kohulan.rajan@uni-jena.de>`, already set in this repo's git config.
  - Conventional messages.
  - No `Co-Authored-By` or "Generated with" lines, no tool names, and no temporary or home paths in messages or files.
  - Stage explicit paths only; `git add -A` is blocked by a hook.
- Do not push and do not open a pull request without asking the owner.

## Setup (once, before Task 1)

Five local setups, each made with `uv`, with the repo installed editable and `--no-deps`:

| Name | Python | Pins |
|---|---|---|
| `tf212` | 3.10 | `tensorflow==2.12.*` |
| `tf215` | 3.11 | `tensorflow==2.15.1` |
| `tf216` | 3.11 | `tensorflow==2.16.*` `keras==3.0.*` |
| `tf220` | 3.12 | `tensorflow==2.20.*` |
| `tf222` | 3.12 | `tensorflow==2.22.*` `tf-keras==2.22.*` (`tf-keras` only for the Review Focus 5 test) |

Every setup also gets: `scikit-image pillow opencv-python matplotlib scipy pystow "pypdfium2>=4.30.0,<6" PyMuPDF pytest packaging setuptools psutil h5py`.

```bash
uv venv --python 3.11 "$ENVS/tf215"
uv pip install --python "$ENVS/tf215/bin/python" "tensorflow==2.15.1" scikit-image pillow opencv-python matplotlib scipy pystow "pypdfium2>=4.30.0,<6" PyMuPDF pytest packaging setuptools psutil h5py
uv pip install --python "$ENVS/tf215/bin/python" --no-deps -e .
```

- Set `PYSTOW_HOME` to a folder that holds `DECIMER-Segmentation_model/mask_rcnn_molecule.h5` with the sha256 above.
- Test command (`$E` is one setup):
  `PYSTOW_HOME=... $ENVS/$E/bin/python -m pytest tests -rA -p no:cacheprovider`
- Baseline before Task 1: on `tf215`, `157 passed, 2 skipped`.
- Per task, run the suite on `tf215` with `DECIMER_GOLDEN_TOLERANCE_PX=0` and on `tf222`, the two ends. Task 9 runs all five, with `0` on `tf212` and `tf215`.

## Review Focus

1. The model is rebuilt in one process after `reset_model()` + `set_inference_config(post_nms_rois=300, ...)`, as the CLI `--fast` path does. That gives another static ROI count (300). It must load and predict on Keras 3. Test in Task 3.
2. A batch of 2 images per call (`IMAGES_PER_GPU=2` in a user config) through the new `TimeDistributed` must give the same values as Keras's. Test in Task 3.
3. A page with no structures on Keras 3 must give empty lists, not a crash. The blank page in the golden test (Task 1) covers it.
4. A user who calls the old `decimer_segmentation.complete_structure_mask` on OpenCV 5 must get the 1.6.0 masks. Legacy test in Task 1, fix in Task 2.
5. TF ≥ 2.16 with `TF_USE_LEGACY_KERAS=1` and `tf-keras` installed (common next to other TF packages): `tensorflow.keras` is then Keras 2. It must still load and predict the same. Test in Task 3.

---

### Task 1: Pin the 1.6.0 behaviour (characterization tests and fixtures)

Run this task on the unchanged 1.6.0 code, in `tf215`. The fixtures it writes are the reference for every later task.

**Files:**
- Create: `tests/golden.py` (fixture builder and loaders, runnable as `python -m tests.golden`)
- Create: `tests/data/test_page_p001.png`, `tests/data/golden_boxes_1.6.0.json`, `tests/data/legacy_complete_structure_1.6.0.npz`
- Create: `tests/test_golden_predictions.py`, `tests/test_legacy_mask_expansion.py`, `tests/test_package_names.py`
- Modify: `tests/conftest.py` (strict model mode)

**Interfaces:**
- Produces:
  - `tests.golden.golden_pages() -> dict[str, np.ndarray]`, keyed `"test_page_p001"`, `"caffeine"` and `"blank"`. All three are BGR uint8:
    - `"test_page_p001"`: the committed PNG.
    - `"caffeine"`: `Validation/Abstract1.png` alpha-blended on white, the same way as `caffeine_page()` in `tests/test_detect_forward_pass.py`.
    - `"blank"`: `np.full((3508, 2480, 3), 255, np.uint8)`.
  - `tests.golden.predict_boxes(image) -> {"expand": list[list[int]], "noexpand": list[list[int]]}`, made with `segment_chemical_structures(image, expand=..., return_bboxes=True)`.
  - `tests.golden.legacy_case() -> (image, masks, max_depiction_size)`: it loads the committed `tests/data/legacy_page.png` and the masks stored in `legacy_complete_structure_1.6.0.npz`, with `max_depiction_size = (300, 300)`.
    - The page is a synthetic BGR page, 1200 × 1600, drawn once by the generator with cv2:
      - a hexagon ring with an "OH" label,
      - a 1500 px horizontal rule (a table border),
      - a long diagonal line.
    - The 3 non-empty input masks cover part of the ring, cross the rule, and sit on the label.
    - Never draw the page at test time. OpenCV 4.11 and 5.1 draw lines and text differently (measured), so a page drawn at test time differs between setups, and with it the masks.
    - With the same saved page, both mask codes gave identical masks on OpenCV 4.11 with NumPy 1.26 and on OpenCV 5.1 with NumPy 2.5 (measured).
  - `tests.golden.NAMES_1_6_0` (59 names) and `tests.golden.OLD_MODULE_NAMES` (17 names), copied from §6.1 and from this task.

- [ ] **Step 1: Write the fixture builder `tests/golden.py`.**
  `python -m tests.golden write` does three things:
  - renders page 1 of `Validation/test_page.pdf` with `ds._load_pdf_pages(path, "pdfium")` and writes `tests/data/test_page_p001.png`, if it is missing;
  - writes `golden_boxes_1.6.0.json` as `{"made_with": {"decimer_segmentation": ..., "tensorflow": ..., "numpy": ..., "opencv": ...}, "pages": {name: predict_boxes(img)}}`;
  - draws the legacy page and its 3 input masks once, writes `tests/data/legacy_page.png`, and writes the `.npz`: the input masks, and `np.packbits` of `complete_structure.complete_structure_mask(image, masks, (300, 300))` with its shape.

  `NAMES_1_6_0`:

```python
NAMES_1_6_0 = [
    "DEFAULT_PDF_BACKEND", "InferenceConfig", "List", "MODEL_DOWNLOAD_URL", "MODEL_FILENAME",
    "Optional", "PDF_BACKENDS", "PDF_RENDER_DPI", "Tuple", "Union", "annotations", "apply_masks",
    "argparse", "binarize_image", "binary_dilation", "binary_erosion", "complete_structure",
    "complete_structure_mask", "contextlib", "cv2", "decimer_segmentation",
    "detect_horizontal_and_vertical_lines", "detect_lines", "determine_depiction_size_with_buffer",
    "download_trained_weights", "expand_masks", "expansion_coordination", "filter_duplicate_masks",
    "find_equidistant_points", "get_bnw_image", "get_expanded_masks", "get_model",
    "get_mrcnn_results", "get_seeds", "get_square_image", "itertools", "label", "logger",
    "logging", "main", "modellib", "moldetect", "mrcnn", "np", "optimized_complete_structure", "os",
    "plot_it", "plt", "pystow", "reset_model", "rgb2gray", "save_images",
    "segment_chemical_structures", "segment_chemical_structures_from_file",
    "set_inference_config", "tf", "threading", "threshold_otsu", "visualize",
]
OLD_MODULE_NAMES = [
    "binarize_image", "binary_dilation", "binary_erosion", "complete_structure_mask",
    "detect_horizontal_and_vertical_lines", "detect_lines", "expand_masks",
    "expansion_coordination", "filter_duplicate_masks", "find_equidistant_points", "get_seeds",
    "itertools", "label", "plot_it", "plt", "rgb2gray", "threshold_otsu",
]
```

- [ ] **Step 2: Generate the fixtures on 1.6.0.**
  Run: `PYSTOW_HOME=... $ENVS/tf215/bin/python -m tests.golden write`
  Expected:
  - `test_page_p001` has 5 boxes in both `expand` and `noexpand`.
  - `blank` has none.
  - `made_with.decimer_segmentation == "1.6.0"`.

- [ ] **Step 3: Write the tests.**
  - `tests/test_golden_predictions.py::test_prediction_matches_1_6_0[page-mode]` (`requires_model`): same number of boxes, and `max(abs(edge difference)) <= tolerance` box by box in order.
    - The tolerance is `int(os.environ.get("DECIMER_GOLDEN_TOLERANCE_PX", "2"))`.
    - The default of 2 px is for CI machines.
    - On this machine, the per-task runs on `tf215` (and on `tf212` in Task 9) set it to `0`: the fixtures were made here, so any difference there is a real change.
  - `tests/test_legacy_mask_expansion.py::test_old_complete_structure_mask_matches_1_6_0`: `np.array_equal` with the unpacked `.npz` masks.
  - `tests/test_package_names.py`:
    - `test_every_1_6_0_name_resolves`, in a fresh subprocess:
      - Right after `import decimer_segmentation`, check `complete_structure` first, before any old name. Today the attribute exists only because the old module is imported at package import; after Task 4 it must still resolve on its own.
      - Then check that all 59 names resolve.
    - `test_old_names_come_from_the_old_module`: for the 17, the result `is getattr(decimer_segmentation.complete_structure, name)`.

- [ ] **Step 4: Strict model mode in `tests/conftest.py`.**
  When the env var `DECIMER_REQUIRE_MODEL=1` is set and the weights are missing, `pytest_collection_modifyitems` raises `pytest.UsageError("DECIMER_REQUIRE_MODEL=1 but no weights at <path>")` instead of skipping. CI sets it (Task 7).

- [ ] **Step 5: Run.**
  - `tf215`: all pass (`157 + new` passed, 2 skipped).
  - `tf222`: collection fails with the NumPy 2 `VisibleDeprecationWarning` `AttributeError`. That is the expected red state.

- [ ] **Step 6: Commit** `test: pin the 1.6.0 prediction, old mask code and package names`.

### Task 2: NumPy 2 and OpenCV 5

**Files:**
- Modify: `decimer_segmentation/optimized_complete_structure.py:20` and `:248-252`
- Modify: `decimer_segmentation/complete_structure.py:191-192`
- Create: `tests/test_numpy_opencv_compat.py`

**Interfaces:**
- Produces: no new names. `_detect_hough_lines` and `detect_lines` accept `HoughLinesP` output shaped (N, 1, 4), (N, 4) or `None`.

- [ ] **Step 1: Failing tests.**
  - `test_hough_lines_accept_both_opencv_shapes[module]`, for the optimized `_detect_hough_lines` and the old `detect_lines`: monkeypatch `cv2.HoughLinesP` in that module to return the same lines as (N, 1, 4) and as (N, 4). The two results must be equal and must have some True or 255 pixels. With `None`, the result is all False or 0.
  - `test_import_without_numpy_visible_deprecation_warning`: a subprocess runs `import numpy; del numpy.VisibleDeprecationWarning; import decimer_segmentation`. Skip if `numpy` has no `exceptions` module (NumPy < 1.25). Expect exit code 0.
- [ ] **Step 2: Run.** On `tf215` both fail: (N, 4) cannot be unpacked, and the import fails.
- [ ] **Step 3: Implement.**
  - In both modules, iterate `lines.reshape(-1, 4)`. The values stay NumPy int32, as before.
  - Filter `getattr(np, "exceptions", np).VisibleDeprecationWarning`.
- [ ] **Step 4: Run.**
  - `tf215` with `DECIMER_GOLDEN_TOLERANCE_PX=0`: all pass.
  - `tf222`: the import works. The compat, legacy and package-name tests pass. Every test that loads the real model (golden and others) still fails on the Keras 3 weight load; Task 3 fixes it.
- [ ] **Step 5: Commit** `fix: work with NumPy 2 and OpenCV 5 (HoughLinesP shape)`.

### Task 3: Keras 3 model (TimeDistributed, weight loading)

**Files:**
- Modify: `decimer_segmentation/mrcnn/model.py`. Add the class above `compute_backbone_shapes`; change the 11 `KL.TimeDistributed(` call sites (lines 604–662) and `load_weights` (1112–1141).
- Create: `tests/test_keras_compat.py`

**Interfaces:**
- Produces:
  - `decimer_segmentation.mrcnn.model.TimeDistributed(layer: KL.Layer, **kwargs)`, a `KL.Layer` with `call(inputs, training=None)`. It reshapes `(batch, rois, *rest)` to `(-1, *rest)` with the static `rest`, calls `layer(x, training=training)`, then reshapes to `(batch, rois, *out_rest)`. It keeps the static ROI count when `inputs.shape[1]` is known.
  - `MaskRCNN.load_weights(filepath, by_name=False, exclude=None)`, same signature. It calls `self.keras_model.load_weights(filepath, by_name=by_name)`. With `exclude`:
    - it saves `get_weights()` of the excluded layers,
    - loads with `by_name=True, skip_mismatch=True` (exclude exists for layers whose shapes differ from the file, for example another class count),
    - then puts the saved weights back.
    - Difference from 1.6.0, in this training-only path: a non-excluded layer with a shape mismatch is skipped with a Keras warning instead of raising.
- The 17 wrapper layer names stay:
  - `mrcnn_class_conv1`, `mrcnn_class_bn1`, `mrcnn_class_conv2`, `mrcnn_class_bn2`, `mrcnn_class_logits`, `mrcnn_class`, `mrcnn_bbox_fc`,
  - `mrcnn_mask_conv1`–`4`, `mrcnn_mask_bn1`–`4`, `mrcnn_mask_deconv`, `mrcnn_mask`.

- [ ] **Step 1: Failing tests (`tests/test_keras_compat.py`).**
  - `test_time_distributed_matches_keras[batch=1|2][Conv2D|BatchNorm|Dense|Conv2DTranspose]`:
    - Inputs: random `(batch, 5, 7, 7, 8)` float32; for Dense, `(batch, 5, 8)`.
    - Give the inner layer random weights; for BatchNorm, a positive variance.
    - Compare with `KL.TimeDistributed` on the same inner layer: same shape, `assert_allclose(atol=1e-6)`.
    - Covers Review Focus 2.
  - `test_time_distributed_keeps_static_roi_count`: on `KL.Input((500, 8))` with Dense(3), `output.shape[1] == 500`.
  - `test_inference_model_has_no_keras_time_distributed`: build `MaskRCNN("inference", InferenceConfig(), tmp_path)`. No layer is a `KL.TimeDistributed`, and the 17 names above are `modellib.TimeDistributed`.
  - `test_model_module_uses_no_private_keras_api`: `"tensorflow.python.keras"` does not appear in the source of `mrcnn/model.py`.
  - `test_every_weighted_layer_is_in_the_weights_file` (`requires_model`):
    - Open the `.h5` (use `model_weights` if `layer_names` is not in the top-level attrs).
    - Every model layer that has weights must appear in `layer_names`.
    - Its sorted weight shapes must equal the sorted shapes of the file's `weight_names` for that layer.
  - `test_load_weights_exclude_keeps_those_layers` (`requires_model`): use a model built with a config of `NUM_CLASSES = 3` (the file has 2), so the head shapes differ. After `load_weights(path, by_name=True, exclude=["mrcnn_class_logits", "mrcnn_bbox_fc", "mrcnn_mask"])`:
    - there is no error;
    - the 3 excluded layers still have their pre-load weights;
    - `fpn_c5p5` has the file's weights.
  - `test_first_call_is_not_unrolled` (`requires_model`, `slow`):
    - A fresh model, on `golden_pages()["test_page_p001"]`. Build it once in a module-scoped fixture that times its first `detect()`; the weights-file test reuses this model. Extra builds cost memory and minutes in each CI job.
    - The first `detect()` takes less than 10 × the median of the next 3 calls.
  - `test_reconfigured_model_is_rebuilt_and_predicts` (`requires_model`, `slow`), Review Focus 1:
    - Save the 4 attributes that `set_inference_config` changes.
    - Run `reset_model()` and `set_inference_config(post_nms_rois=300, detection_max_instances=30)`.
    - Segment the test page with `expand=False`: between 1 and 30 boxes.
    - In `finally`, restore the attributes and `reset_model()`.
  - `test_legacy_keras_env_predicts_the_same` (`requires_model`, `slow`), Review Focus 5:
    - Skip unless `tf_keras` is installed and TF ≥ 2.16.
    - A subprocess with `TF_USE_LEGACY_KERAS=1` prints `predict_boxes(test page)` as JSON.
    - It must be within 2 px of the golden boxes.
- [ ] **Step 2: Run on `tf222`.**
  - The wrapper tests fail: the name is not defined.
  - The weights test fails with `NotImplementedError`.
- [ ] **Step 3: Implement.**
  - Add the class and use it at the 11 call sites, with the same `name=` values.
  - Replace the body of `load_weights`.
  - Above the training-only code (`DetectionTargetLayer`, the losses), add one comment: "Training graph: Keras 2 only; MaskRCNN has no train()".
- [ ] **Step 4: Run.**
  - `tf215` and `tf222`: all pass.
  - On `tf215`, the golden test also passes at 0 px.
  - Then run the 39-page check on `tf215` (§8 item 2, tools in `docs/design/2026-12-08-tensorflow-upgrade-tools/`). It must be bit-identical to `reference-1.6.0-tf2.15.1`.
  - If anything differs, use `KL.TimeDistributed` on Keras 2 (`keras.__version__` < 3) and record that in the commit message (§5.3 fallback).
- [ ] **Step 5: Commit** `feat: run on Keras 3 (TF 2.16+) with the same predictions`.

### Task 4: Old mask names load lazily and warn

**Files:**
- Modify: `decimer_segmentation/__init__.py`, `decimer_segmentation/complete_structure.py` (top)
- Modify: `tests/test_package_names.py`

**Interfaces:**
- Consumes: `tests.golden.NAMES_1_6_0`, `OLD_MODULE_NAMES`.
- Produces: package `__getattr__(name)`. For a name in `OLD_MODULE_NAMES`, it emits `DeprecationWarning("decimer_segmentation.<name> is the old mask expansion in decimer_segmentation.complete_structure and will be removed; the pipeline uses decimer_segmentation.optimized_complete_structure")`, imports `complete_structure`, and returns its attribute. For `complete_structure` itself, it returns the submodule; importing it gives the module's own warning. `segmentation_model` stays as today.

- [ ] **Step 1: Failing tests.**
  - `test_package_does_not_import_matplotlib_or_skimage`: a subprocess with an import watcher, as in `test_the_package_never_imports_pymupdf_unless_asked_to`. During `import decimer_segmentation`, no import of `matplotlib` or `skimage` may start from a frame inside the `decimer_segmentation` package.
    - Do not check `sys.modules` instead: Keras 3.16 imports matplotlib itself when TensorFlow is imported (measured in the TF 2.20 and 2.22 setups, from `keras/src/visualization/plot_image_gallery.py`; Keras 3.0.5 does not).
  - `test_old_names_warn`: `pytest.warns(DeprecationWarning)` around `getattr(decimer_segmentation, "binarize_image")`.
  - `test_importing_the_old_module_warns`: a subprocess records warnings (`warnings.catch_warnings(record=True)` with `simplefilter("always")`) around `import decimer_segmentation.complete_structure`. Among them there is a `DeprecationWarning` whose message names `complete_structure`. Do not use `-W error`: third-party import warnings would fail it.
- [ ] **Step 2: Run.** The three new tests fail. The Task 1 name tests pass.
- [ ] **Step 3: Implement.**
  - Remove `from .complete_structure import *`.
  - After `from .decimer_segmentation import *`, delete `complete_structure_mask` from the package namespace (the trap in §6.1), so that `__getattr__` serves the old one.
  - `complete_structure.py` calls `warnings.warn(..., DeprecationWarning, stacklevel=2)` at import.
  - The test modules that import `complete_structure` on purpose get `pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")`.
- [ ] **Step 4: Run** `tf215` and `tf222`. All pass, including all Task 1 tests.
- [ ] **Step 5: Commit** `fix: stop loading the old mask code on import; keep its names with a deprecation warning`.

### Task 5: Packaging

**Files:**
- Modify: `setup.py`, `requirements.txt`
- Create: `tests/test_packaging.py` (use the `runpy` + monkeypatched `setuptools.setup` pattern of `tests/test_pdf_backends.py:650`)

- [ ] **Step 1: Failing tests.**
  - `test_tensorflow_range`: the specifier `== SpecifierSet(">=2.12.0,<2.23")`.
  - `test_same_requirements_on_every_platform`: monkeypatch `platform.processor` to `"arm"`, `"i386"` and `"x86_64"`, and `platform.system` to `"Darwin"` and `"Linux"`. `install_requires` is identical for all of them.
  - `test_unused_dependencies_are_gone`: none of `numba`, `ipython`, `requests` is in `install_requires`.
  - `test_numpy_minimum`: `"1.22.0"` is in the specifier and `"1.21.9"` is not.
  - `test_tests_are_not_packaged`: no entry of `packages` is `tests` or starts with `tests.`.
  - `test_python_classifiers`: 3.10, 3.11, 3.12, 3.13 and 3.14 are all present.
  - `test_requirements_txt_matches`: it has the line `tensorflow>=2.12.0,<2.23`, and no `numba`, `IPython` or `requests` lines.
- [ ] **Step 2: Run.** They fail.
- [ ] **Step 3: Implement** the §5.6 changes.
  - The version stays `1.6.0` until Task 9.
  - In `requirements.txt`, keep the dev and doc tools.
- [ ] **Step 4: Run** on `tf215`: all pass.
  Also build a wheel into a temporary folder (`uv build --wheel -o <tmp dir>`) and confirm that the wheel has no `tests/` folder (`unzip -l`).
- [ ] **Step 5: Commit** `build: support TensorFlow 2.12-2.22 and drop unused dependencies`.

### Task 6: Make the weak tests real

**Files:**
- Modify: `tests/test_mask_expansion.py`, `tests/test_segmentation.py`

- [ ] **Step 1: Rewrite the assertions.**
  - `test_binarize_image`: keep it as it is.
  - `test_get_seeds`: with `image = np.array([[1,1,1],[1,0,1],[1,1,1]], bool)` (True means white), a mask of ones and an exclusion of zeros, `get_seeds(...) == [(1, 1)]`.
  - `test_expand_masks`: `expand_masks(np.array([[False, False, True, True, True]]), [(0, 0)], mask)` equals `[[True, True, False, False, False]]` (`assert_array_equal`).
  - `test_expansion_coordination`: with the same image and the mask `[[True, True, False, True, True]]`, the result is `[[True, True, False, False, False]]`.
  - Delete `test_complete_structure_mask(): pass`; Task 1's legacy test replaces it.
  - In `tests/test_segmentation.py`:
    - `test_segment_synthetic_image` and `test_full_pipeline_empty_image` get `@pytest.mark.requires_model` and lose the `try/except`. The empty image gives `== []`.
    - The skipped benchmark imports `complete_structure_mask` from `decimer_segmentation.optimized_complete_structure`.
- [ ] **Step 2: Run** on `tf215` and `tf222`. All pass. If one of the rewritten expectations fails, the old test was hiding a real behaviour. Stop and report it; do not edit the expectation.
- [ ] **Step 3: Commit** `test: make the mask-expansion and pipeline tests assert real results`.

### Task 7: CI matrix

**Files:**
- Modify: `.github/workflows/check_errors_and_test.yml`
- Delete: `.github/workflows/release_please.yml`

- [ ] **Step 1: Write the workflow.**
  - The `test` job has a matrix of the five §5.7 rows. Each row installs the matrix `tensorflow` (and `keras` for `keras3-first`) with pip, then `pip install -e ".[pdf]" pytest`.
  - `actions/checkout@v4`, `actions/setup-python@v5`.
  - `env: DECIMER_REQUIRE_MODEL: "1"`.
  - Weights:
    - `actions/cache@v4` on `~/.data/DECIMER-Segmentation_model`, with the key `seg-weights-10663579-329120fa`.
    - On a cache miss: `curl -L --fail -o ~/.data/DECIMER-Segmentation_model/mask_rcnn_molecule.h5 "https://zenodo.org/record/10663579/files/mask_rcnn_molecule.h5?download=1"`, then a `sha256sum -c` against the global sha256.
  - Run `pytest -rA`.
  - A `lint` job: Python 3.11, `pip install flake8`, `flake8 .` (the config is in `tox.ini`).
  - `release-please` keeps its current step and settings, with `needs: [test, lint]`.
- [ ] **Step 2: Check.**
  - `uv run --with pyyaml python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/check_errors_and_test.yml'))"` exits 0.
  - If `actionlint` is available, it reports nothing.
  - `flake8 .` passes locally (`uv run --with flake8 flake8 .`).
- [ ] **Step 3: Commit** `ci: test TF 2.12, 2.15, 2.16 (Keras 3.0), 2.20 and 2.22 with the real model`.

### Task 8: Docs and comments

**Files:**
- Modify: `README.md`, `DECIMER_Segmentation_notebook.ipynb`, `CITATION.cff`, `decimer_segmentation/decimer_segmentation.py:9-13`, `decimer_segmentation/mrcnn/utils.py:26`

- [ ] **Step 1: Edit.**
  - **README:**
    - The CLI output goes to `<input>_output/segments`.
    - The model DOI is `10.5281/zenodo.10663579` (v1.2.0).
    - A "Supported versions" line: TensorFlow 2.12–2.22, Python 3.10–3.14, NumPy 1 and 2.
    - A short "Upgrading to 1.7" note: no API change, the old `complete_structure` names are deprecated, and `numba`, `IPython` and `requests` are no longer installed.
  - **Notebook:**
    - Remove the `pymupdf` imports and the `pdf_extract` cell (cell 2).
    - Render with `segment_chemical_structures_from_file`, or read pages with `decimer_segmentation.decimer_segmentation._load_pdf_pages`, which gives BGR.
    - Pass BGR arrays.
    - Clear all outputs.
  - **CITATION.cff:** `url: "https://github.com/Kohulan/DECIMER-Image-Segmentation"`. The version and date come in Task 9.
  - **Header comment:** the proposal change is `POST_NMS_ROIS: 1000→500`. Remove the `DETECTION_MAX: 100→50` claim.
  - **`COCO_MODEL_URL`:** a comment that it holds the COCO base weights for training (Zenodo 18412030), that inference does not use them, and that nothing in the package calls it.
- [ ] **Step 2: Check the notebook.**
  - Turn its code cells into a script: `uv run --with nbformat python -c ...`, `jupyter nbconvert --to script`, or an equivalent.
  - Run the script in `tf222` with `MPLBACKEND=Agg` and `PYSTOW_HOME=...`. It ends with exit code 0.
  - `nbformat.validate` passes.
- [ ] **Step 3: Commit** `docs: supported versions, upgrade note, notebook without PyMuPDF, correct model DOI`.

### Task 9: Verify on five setups, version 1.7.0, pull request text

**Files:**
- Modify: `setup.py` (`version`), `decimer_segmentation/__init__.py` (`__version__`), `CITATION.cff` (`version: 1.7.0`, `date-released:` the release date)
- Modify: `tests/test_packaging.py` (version test)

- [ ] **Step 1: Failing test** `test_versions_agree`: setup.py's `version` equals `decimer_segmentation.__version__`, equals the `CITATION.cff` `version`, and all three are `"1.7.0"`.
- [ ] **Step 2: Bump the three versions.** The test passes.
- [ ] **Step 3: Full suite on all five setups.** Each gives `N passed, 2 skipped`, with the same N; record N.
- [ ] **Step 4: §8 checks.** Use the tools in `docs/design/2026-12-08-tensorflow-upgrade-tools/`; their README has the commands.
  - **39 pages** against `reference-1.6.0-tf2.15.1`:
    - `tf215`: `{"same_raw_masks": 39, "same_segments_expand": 39, ...}`, score difference 0.
    - `tf222`: `same_boxes_expand` and `same_segments_expand` both 39.
    - `expand=False`: 39/39 on both, using the `bboxes_noexpand` and `segs_noexpand` keys.
  - **MARCUS check** on all five: `[3, 3, 3, 3, 3]`, with boxes equal to 1.6.0's.
  - **Speed**, 3 alternating rounds of `bench.py`, 1.6.0 (`git stash`, or a worktree at `0c3bd96`) against this branch:
    - on `tf215`, at most 5 % slower in start-up and in mean `detect()`;
    - `tf222` not slower than 1.6.0 on `tf215`.
    - Note any other load on the machine.
  - **Memory:** `memcheck.py`, 100 calls on `tests/data/test_page_p001.png`. `tf222` grows no more than 1.6.0 on `tf215`.
- [ ] **Step 5: Commit** `chore: bump version to 1.7.0` (as commit `0b604aa` did for 1.6.0; `chore: release ...` is release-please's own pattern). Write the pull request text with the numbers from Step 3 and Step 4, plus "Not run on a GPU" (unless a GPU run happened), into the hand-off message. The text has no attribution lines.
- [ ] **Step 6: Ask the owner before pushing** the branch or opening the pull request.
