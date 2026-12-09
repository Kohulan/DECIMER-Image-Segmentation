"""set_inference_config() changes only the settings it is given, and each model keeps its own copy.

Issue 131: set_inference_config(detection_min_confidence=0.3) also set the detection limit to 50
and the pre-NMS limit to 3000 (the defaults of its other arguments), so dense pages lost boxes.
"""
import sys
import threading

import numpy as np
import pytest

from decimer_segmentation import decimer_segmentation as ds

DEFAULTS = {
    "POST_NMS_ROIS_INFERENCE": 500,
    "DETECTION_MAX_INSTANCES": 100,
    "DETECTION_MIN_CONFIDENCE": 0.75,
    "PRE_NMS_LIMIT": 6000,
}


def current(config) -> dict:
    return {name: getattr(config, name) for name in DEFAULTS}


@pytest.mark.parametrize(
    "kwargs, changed",
    [
        ({}, {}),
        ({"detection_min_confidence": 0.3}, {"DETECTION_MIN_CONFIDENCE": 0.3}),
        ({"detection_max_instances": 30}, {"DETECTION_MAX_INSTANCES": 30}),
        ({"post_nms_rois": 300}, {"POST_NMS_ROIS_INFERENCE": 300, "PRE_NMS_LIMIT": 1800}),
    ],
    ids=["nothing", "confidence", "detection-limit", "post-nms-rois-and-pre-nms-limit"],
)
def test_only_the_settings_given_change(inference_settings, kwargs, changed):
    assert current(inference_settings) == DEFAULTS

    ds.set_inference_config(**kwargs)

    assert current(inference_settings) == {**DEFAULTS, **changed}


def test_the_fast_option_keeps_its_settings(inference_settings, monkeypatch, tmp_path):
    """--fast has meant 300 ROIs, 30 detections, confidence 0.7 and a pre-NMS limit of 1800."""
    monkeypatch.setattr(ds, "segment_chemical_structures_from_file", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", ["decimer-segmentation", "-i", str(tmp_path / "p.png"), "--fast"])

    ds.main()

    assert current(inference_settings) == {
        "POST_NMS_ROIS_INFERENCE": 300,
        "DETECTION_MAX_INSTANCES": 30,
        "DETECTION_MIN_CONFIDENCE": 0.7,
        "PRE_NMS_LIMIT": 1800,
    }


class RecordingMaskRCNN:
    def __init__(self, mode, model_dir, config):
        self.config = config

    def load_weights(self, path, by_name=False):
        pass


@pytest.fixture
def fake_models(inference_settings, monkeypatch, tmp_path):
    """The real model builders, with no download and a Mask R-CNN that only keeps its config."""
    monkeypatch.setenv("PYSTOW_HOME", str(tmp_path))
    monkeypatch.setattr(ds, "download_trained_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(ds.modellib, "MaskRCNN", RecordingMaskRCNN)
    monkeypatch.setattr(ds, "_warmup_model", lambda model: None)


def test_a_change_to_the_loaded_models_config_reaches_no_later_model(fake_models):
    """Issue 131 changed the loaded model's config. That model cannot use the change (the
    settings are part of its graph), so a batch model built later must not use it either: long
    PDFs would then give other results than single pages."""
    ds.get_model().config.DETECTION_MIN_CONFIDENCE = 0.3

    assert ds._inference_config.DETECTION_MIN_CONFIDENCE == 0.75
    assert ds._get_batch_model(4).config.DETECTION_MIN_CONFIDENCE == 0.75


def test_a_models_config_shares_no_list_or_array(fake_models):
    """So a change in place on model.config stays there too: IMAGE_SHAPE is set on the instance,
    MEAN_PIXEL and BACKBONE_STRIDES are kept on the Config class."""
    config = ds.get_model().config
    mutable = {
        name: value for name, value in config.to_dict().items()
        if isinstance(value, (np.ndarray, list, dict))
    }
    assert {"IMAGE_SHAPE", "MEAN_PIXEL", "BACKBONE_STRIDES"} <= set(mutable)

    for other in (ds._inference_config, ds._get_batch_model(4).config):
        for name, value in mutable.items():
            assert getattr(other, name) is not value, name


class SignallingLock:
    """A lock that says when someone starts to wait for it."""

    def __init__(self, lock):
        self.lock = lock
        self.waiting = threading.Event()

    def __enter__(self):
        self.waiting.set()
        return self.lock.__enter__()

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


def test_settings_do_not_change_while_a_model_is_being_loaded(inference_settings, monkeypatch):
    """get_model() holds _model_lock while it loads; set_inference_config() waits for it, so a
    model never copies half-changed settings."""
    lock = SignallingLock(ds._model_lock)
    monkeypatch.setattr(ds, "_model_lock", lock)
    done = threading.Event()

    def change():
        ds.set_inference_config(post_nms_rois=300)
        done.set()

    with lock.lock:
        thread = threading.Thread(target=change, daemon=True)
        thread.start()
        assert lock.waiting.wait(10), "set_inference_config() did not take _model_lock"
        assert not done.is_set()
        assert current(inference_settings) == DEFAULTS
    thread.join(10)

    assert done.is_set()
    assert current(inference_settings) == {
        **DEFAULTS, "POST_NMS_ROIS_INFERENCE": 300, "PRE_NMS_LIMIT": 1800,
    }
