"""set_inference_config() changes only the settings it is given, and each model keeps its own copy.

Issue 131: set_inference_config(detection_min_confidence=0.3) also set the detection limit to 50
and the pre-NMS limit to 3000 (the defaults of its other arguments), so dense pages lost boxes.
"""
import sys

import pytest

from decimer_segmentation import decimer_segmentation as ds

SETTINGS = (
    "POST_NMS_ROIS_INFERENCE", "DETECTION_MAX_INSTANCES", "DETECTION_MIN_CONFIDENCE", "PRE_NMS_LIMIT",
)
DEFAULTS = {
    "POST_NMS_ROIS_INFERENCE": 500,
    "DETECTION_MAX_INSTANCES": 100,
    "DETECTION_MIN_CONFIDENCE": 0.75,
    "PRE_NMS_LIMIT": 6000,
}


def current(config) -> dict:
    return {name: getattr(config, name) for name in SETTINGS}


@pytest.fixture
def settings():
    """The package's inference settings, put back after the test; no model is kept."""
    ds.reset_model()
    saved = current(ds._inference_config)
    yield ds._inference_config
    for name, value in saved.items():
        setattr(ds._inference_config, name, value)
    ds.reset_model()


def test_the_defaults(settings):
    assert current(settings) == DEFAULTS


def test_only_the_confidence_changes(settings):
    ds.set_inference_config(detection_min_confidence=0.3)

    assert current(settings) == {**DEFAULTS, "DETECTION_MIN_CONFIDENCE": 0.3}


def test_only_the_detection_limit_changes(settings):
    ds.set_inference_config(detection_max_instances=30)

    assert current(settings) == {**DEFAULTS, "DETECTION_MAX_INSTANCES": 30}


def test_post_nms_rois_also_sets_the_pre_nms_limit(settings):
    ds.set_inference_config(post_nms_rois=300)

    assert current(settings) == {**DEFAULTS, "POST_NMS_ROIS_INFERENCE": 300, "PRE_NMS_LIMIT": 1800}


def test_no_arguments_change_nothing(settings):
    ds.set_inference_config()

    assert current(settings) == DEFAULTS


def test_the_fast_option_keeps_its_settings(settings, monkeypatch, tmp_path):
    """--fast has meant 300 ROIs, 30 detections, confidence 0.7 and a pre-NMS limit of 1800."""
    seen = {}

    def stop(*args, **kwargs):
        seen.update(current(ds._inference_config))
        raise SystemExit(0)

    monkeypatch.setattr(ds, "segment_chemical_structures_from_file", stop)
    monkeypatch.setattr(sys, "argv", ["decimer-segmentation", "-i", str(tmp_path / "p.png"), "--fast"])
    with pytest.raises(SystemExit):
        ds.main()

    assert seen == {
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
def fake_models(settings, monkeypatch, tmp_path):
    """The real model builders, with a Mask R-CNN that only keeps its config."""
    home = tmp_path / "pystow-home"
    weights = home / "DECIMER-Segmentation_model" / ds.MODEL_FILENAME
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"placeholder")
    monkeypatch.setenv("PYSTOW_HOME", str(home))
    monkeypatch.setattr(ds.modellib, "MaskRCNN", RecordingMaskRCNN)
    monkeypatch.setattr(ds, "_warmup_model", lambda model: None)


def test_a_change_to_the_loaded_models_config_reaches_no_later_model(fake_models):
    """Issue 131 changed the loaded model's config. That model cannot use the change (the
    settings are part of its graph), so a batch model built later must not use it either: long
    PDFs would then give other results than single pages."""
    ds.get_model().config.DETECTION_MIN_CONFIDENCE = 0.3

    assert ds._inference_config.DETECTION_MIN_CONFIDENCE == 0.75
    assert ds._get_batch_model(4).config.DETECTION_MIN_CONFIDENCE == 0.75
