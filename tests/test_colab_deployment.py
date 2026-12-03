import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.colab_deployment import atomic_write_json, valid_cached_record, verify_dataset_gate


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_atomic_json_and_cache_validation(tmp_path):
    output = tmp_path / "result"
    mask = output / "predictions" / "sample.png"
    mask.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((3, 4), dtype=np.uint8)).save(mask)
    sample = {"id": "sample", "image_sha256": "image", "label_sha256": "label"}
    record = {
        "sample_id": "sample", "image_sha256": "image", "label_sha256": "label",
        "artifact_sha256": "artifact", "prediction_sha256": _sha(mask), "shape": [3, 4],
        "confusion": np.eye(9, dtype=int).tolist(),
    }
    atomic_write_json(output / "records" / "sample.json", record)
    assert valid_cached_record(output, sample, "artifact") == record
    assert valid_cached_record(output, sample, "different") is None


def test_dataset_gate_rejects_overlap(tmp_path):
    validation, calibration = tmp_path / "validation", tmp_path / "calibration"
    for directory in (validation, calibration):
        (directory / "images").mkdir(parents=True)
    (validation / "labels").mkdir()
    image = validation / "images" / "a.tif"
    label = validation / "labels" / "a.tif"
    image.write_bytes(b"image")
    label.write_bytes(b"label")
    calibration_image = calibration / "images" / "a.tif"
    calibration_image.write_bytes(b"calibration")
    validation_sample = {"id": "same", "image": "images/a.tif", "label": "labels/a.tif", "image_sha256": _sha(image), "label_sha256": _sha(label), "image_bytes": 5, "label_bytes": 5}
    calibration_sample = {"id": "same", "image": "images/a.tif", "image_sha256": _sha(calibration_image), "image_bytes": 11, "split_role": "checkpoint_author_training_calibration_only"}
    (validation / "manifest.json").write_text(json.dumps({"sample_count": 1, "samples": [validation_sample]}), encoding="utf-8")
    (calibration / "manifest.json").write_text(json.dumps({"sample_count": 1, "samples": [calibration_sample]}), encoding="utf-8")
    try:
        verify_dataset_gate(validation, calibration, calibration_count=1, validation_count=1)
    except ValueError as error:
        assert "overlap" in str(error).lower()
    else:
        raise AssertionError("Expected overlap rejection")
