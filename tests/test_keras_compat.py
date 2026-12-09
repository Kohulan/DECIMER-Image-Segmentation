"""The Mask R-CNN model builds, loads its weights and predicts on Keras 2 (TF <= 2.15) and Keras 3.

Keras 3's TimeDistributed runs a Python loop over the ROI axis when that axis is static (500 ROIs
in the class head, 100 in the mask head), which made the first call take about 70 s on CPU. The
package's own TimeDistributed folds the ROI axis into the batch axis instead, as Keras 2 did.
"""

import importlib.util
import inspect
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pystow
import pytest
import tensorflow as tf
import tensorflow.keras.layers as KL

from decimer_segmentation import decimer_segmentation as ds
from decimer_segmentation.mrcnn import model as modellib
from tests.golden import GOLDEN_JSON, REPO_ROOT, assert_boxes_match, golden_pages

WRAPPER_NAMES = {
    "mrcnn_class_conv1", "mrcnn_class_bn1", "mrcnn_class_conv2", "mrcnn_class_bn2",
    "mrcnn_class_logits", "mrcnn_class", "mrcnn_bbox_fc",
    "mrcnn_mask_conv1", "mrcnn_mask_conv2", "mrcnn_mask_conv3", "mrcnn_mask_conv4",
    "mrcnn_mask_bn1", "mrcnn_mask_bn2", "mrcnn_mask_bn3", "mrcnn_mask_bn4",
    "mrcnn_mask_deconv", "mrcnn_mask",
}
INNER_LAYERS = {
    "Conv2D": (lambda: KL.Conv2D(4, (3, 3), padding="same"), (7, 7, 8)),
    "BatchNorm": (lambda: modellib.BatchNorm(), (7, 7, 8)),
    "Dense": (lambda: KL.Dense(3), (8,)),
    "Conv2DTranspose": (lambda: KL.Conv2DTranspose(4, (2, 2), strides=2), (7, 7, 8)),
}


def weights_path():
    return os.path.join(str(pystow.join("DECIMER-Segmentation_model")), ds.MODEL_FILENAME)


def weights_file_group(handle):
    """The h5 group that holds the layers (a full-model save keeps them under model_weights)."""
    if "layer_names" not in handle.attrs and "model_weights" in handle:
        return handle["model_weights"]
    return handle


def decoded(names):
    return [name.decode() if isinstance(name, bytes) else name for name in names]


def give_random_weights(layer, rng):
    weights = []
    for weight in layer.get_weights():
        values = rng.standard_normal(weight.shape).astype(np.float32)
        weights.append(values)
    if isinstance(layer, KL.BatchNormalization):
        weights[3] = np.abs(weights[3]) + 0.5  # moving variance must be positive
    layer.set_weights(weights)


@pytest.mark.parametrize("name", sorted(INNER_LAYERS))
@pytest.mark.parametrize("batch", [1, 2])
def test_time_distributed_matches_keras(batch, name):
    make_layer, step_shape = INNER_LAYERS[name]
    rng = np.random.default_rng(0)
    inputs = rng.standard_normal((batch, 5) + step_shape).astype(np.float32)
    inner = make_layer()
    inner(inputs[:, 0])  # build the weights
    give_random_weights(inner, rng)

    ours = np.asarray(modellib.TimeDistributed(inner)(inputs, training=False))
    keras = np.asarray(KL.TimeDistributed(inner)(inputs, training=False))

    assert ours.shape == keras.shape
    # float32 values up to about 15: the two layers give the convolution different batch sizes,
    # so the CPU library may pick other kernels and round the last few bits differently (seen on
    # CI: 1.4e-6 at 4.2, about 3 float32 steps). A relative tolerance of 1e-6 is about 8 steps.
    np.testing.assert_allclose(ours, keras, rtol=1e-6, atol=1e-6)


def test_time_distributed_keeps_static_roi_count():
    output = modellib.TimeDistributed(KL.Dense(3))(KL.Input((500, 8)))

    assert output.shape[1] == 500


def test_inference_model_has_no_keras_time_distributed(tmp_path):
    model = modellib.MaskRCNN("inference", ds.InferenceConfig(), str(tmp_path))
    layers = model.keras_model.layers

    assert not [layer.name for layer in layers if isinstance(layer, KL.TimeDistributed)]
    wrapped = {layer.name for layer in layers if isinstance(layer, modellib.TimeDistributed)}
    assert wrapped == WRAPPER_NAMES


def test_model_module_uses_no_private_keras_api():
    assert "tensorflow.python.keras" not in inspect.getsource(modellib)


@pytest.fixture(scope="module")
def loaded_model(tmp_path_factory):
    """A model built and loaded with the trained weights here."""
    model = modellib.MaskRCNN(
        "inference", ds.InferenceConfig(), str(tmp_path_factory.mktemp("logs"))
    )
    model.load_weights(weights_path(), by_name=True)
    return model


@pytest.mark.requires_model
@pytest.mark.slow
def test_every_weighted_layer_is_in_the_weights_file(loaded_model):
    model = loaded_model
    with h5py.File(weights_path(), "r") as handle:
        group = weights_file_group(handle)
        layer_names = decoded(group.attrs["layer_names"])
        for layer in model.keras_model.layers:
            if not layer.weights:
                continue
            assert layer.name in layer_names
            stored = group[layer.name]
            file_shapes = sorted(
                tuple(stored[name].shape) for name in decoded(stored.attrs["weight_names"])
            )
            model_shapes = sorted(tuple(weight.shape) for weight in layer.weights)
            assert model_shapes == file_shapes, layer.name


class FewRoisConfig(ds.InferenceConfig):
    POST_NMS_ROIS_INFERENCE = 50  # 500 in InferenceConfig: the class head's ROI axis
    DETECTION_MAX_INSTANCES = 10  # 100 in InferenceConfig: the mask head's ROI axis


def traced_op_count(config, tmp_path) -> int:
    """The number of operations in the traced inference graph of a model for `config`."""
    model = modellib.MaskRCNN("inference", config, str(tmp_path))
    specs = [tf.TensorSpec([1] + list(i.shape[1:]), i.dtype) for i in model.keras_model.inputs]
    function = tf.function(lambda inputs: model.keras_model(inputs, training=False))
    return len(function.get_concrete_function(specs).graph.get_operations())


@pytest.mark.slow
def test_model_graph_does_not_grow_with_the_roi_count(tmp_path):
    """Keras 3's own TimeDistributed unrolls the ROI axis: its graph has 55058 operations with
    500/100 ROIs and 9248 with 50/10 (TF 2.22), and the first call took about 70 s. The package's
    TimeDistributed gives the same graph for any ROI count (4316 operations on TF 2.22, 2997 on
    TF 2.15). This counts operations instead of timing the first call, so a busy machine cannot
    make it fail."""
    default = traced_op_count(ds.InferenceConfig(), tmp_path / "default")
    few = traced_op_count(FewRoisConfig(), tmp_path / "few")

    assert default == few, f"{default} operations with 500/100 ROIs, {few} with 50/10"


class ThreeClassConfig(ds.InferenceConfig):
    NUM_CLASSES = 3  # the weights file has 2, so the head layers differ in shape


@pytest.mark.requires_model
@pytest.mark.slow
def test_load_weights_exclude_keeps_those_layers(tmp_path):
    model = modellib.MaskRCNN("inference", ThreeClassConfig(), str(tmp_path))
    excluded = ["mrcnn_class_logits", "mrcnn_bbox_fc", "mrcnn_mask"]
    before = {
        name: [w.copy() for w in model.keras_model.get_layer(name).get_weights()]
        for name in excluded
    }

    model.load_weights(weights_path(), by_name=True, exclude=excluded)

    for name in excluded:
        after = model.keras_model.get_layer(name).get_weights()
        assert all(np.array_equal(a, b) for a, b in zip(after, before[name])), name
    with h5py.File(weights_path(), "r") as handle:
        stored = weights_file_group(handle)["fpn_c5p5"]
        kernel = stored[decoded(stored.attrs["weight_names"])[0]][()]
    loaded = model.keras_model.get_layer("fpn_c5p5").get_weights()
    assert any(np.array_equal(kernel, weight) for weight in loaded)


@pytest.mark.requires_model
@pytest.mark.slow
def test_reconfigured_model_is_rebuilt_and_predicts():
    """What the CLI's --fast does: another ROI count (300) before the model is built."""
    config = ds._inference_config
    names = [
        "POST_NMS_ROIS_INFERENCE", "DETECTION_MAX_INSTANCES",
        "DETECTION_MIN_CONFIDENCE", "PRE_NMS_LIMIT",
    ]
    saved = {name: getattr(config, name) for name in names}
    try:
        ds.reset_model()
        ds.set_inference_config(post_nms_rois=300, detection_max_instances=30)
        _, boxes = ds.segment_chemical_structures(
            golden_pages()["test_page_p001"], expand=False, return_bboxes=True
        )
        assert 1 <= len(boxes) <= 30
    finally:
        for name, value in saved.items():
            setattr(config, name, value)
        ds.reset_model()


# A stuck child prints the stack of every thread and exits after 9 minutes, so the test fails with
# the place where it stopped instead of blocking the run (one CI run hung in this file for 2 hours).
LEGACY_KERAS_SCRIPT = (
    "import faulthandler\n"
    "faulthandler.dump_traceback_later(540, exit=True)\n"
    "import json\n"
    "from tests.golden import golden_pages, predict_boxes\n"
    "print(json.dumps(predict_boxes(golden_pages()['test_page_p001'])))\n"
)
LEGACY_KERAS_TIMEOUT = 600  # seconds; a backstop if the child cannot even print its stacks


def child_failure(stderr: str) -> str:
    """The child's stack dump if it timed out, else the end of its stderr.

    The dump starts at "Timeout (" and lists the most recent call first, so the place where the
    child stopped is at the start of the dump: the end of stderr alone can miss it.
    """
    start = stderr.rfind("Timeout (")
    return stderr[start:] if start >= 0 else stderr[-4000:]


@pytest.mark.requires_model
@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("tf_keras") is None
    or tuple(int(part) for part in tf.__version__.split(".")[:2]) < (2, 16),
    reason="needs TF >= 2.16 with tf-keras installed",
)
def test_legacy_keras_env_predicts_the_same():
    """TF_USE_LEGACY_KERAS=1 makes tensorflow.keras Keras 2 (tf-keras) on TF >= 2.16."""
    env = dict(os.environ, TF_USE_LEGACY_KERAS="1")
    completed = subprocess.run(
        [sys.executable, "-c", LEGACY_KERAS_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=LEGACY_KERAS_TIMEOUT,
    )
    assert completed.returncode == 0, child_failure(completed.stderr)
    boxes = json.loads(completed.stdout.strip().splitlines()[-1])
    golden = json.loads(GOLDEN_JSON.read_text())["pages"]["test_page_p001"]

    for mode in ("expand", "noexpand"):
        assert_boxes_match(boxes[mode], golden[mode], 2)


def test_time_distributed_config_round_trip():
    layer = modellib.TimeDistributed(KL.Dense(3), name="wrapped_dense")

    clone = modellib.TimeDistributed.from_config(layer.get_config())

    assert clone.name == "wrapped_dense"
    assert isinstance(clone.layer, KL.Dense)
    assert clone.layer.units == 3


def test_model_config_can_be_serialized(tmp_path):
    """keras_model.get_config() and to_json() worked in 1.6.0 (TF <= 2.15) and must keep working."""
    model = modellib.MaskRCNN("inference", ds.InferenceConfig(), str(tmp_path))

    config = model.keras_model.get_config()
    text = model.keras_model.to_json()

    assert any(layer["name"] == "mrcnn_class_conv1" for layer in config["layers"])
    assert "mrcnn_mask_deconv" in text


@pytest.mark.requires_model
@pytest.mark.slow
def test_load_weights_exclude_still_rejects_other_mismatched_layers(tmp_path):
    """As in 1.6.0: a layer that is not excluded and does not fit the file is an error."""
    model = modellib.MaskRCNN("inference", ThreeClassConfig(), str(tmp_path))

    # mrcnn_mask also differs in shape (3 classes instead of 2) but is not excluded
    with pytest.raises(ValueError, match="mrcnn_mask"):
        model.load_weights(
            weights_path(), by_name=True, exclude=["mrcnn_class_logits", "mrcnn_bbox_fc"]
        )


def test_time_distributed_with_unknown_inner_dimensions():
    """A dimension after the ROI axis that is unknown while the model is built is read at run time."""
    rng = np.random.default_rng(1)
    inner = KL.Conv2D(4, (3, 3), padding="same")
    symbolic = KL.Input((5, None, None, 8))
    output = modellib.TimeDistributed(inner)(symbolic)  # must not fail on the None dimensions
    assert output.shape[1] == 5

    inputs = rng.standard_normal((2, 5, 7, 7, 8)).astype(np.float32)
    ours = np.asarray(modellib.TimeDistributed(inner)(inputs))
    keras = np.asarray(KL.TimeDistributed(inner)(inputs))
    np.testing.assert_allclose(ours, keras, rtol=0, atol=1e-6)
