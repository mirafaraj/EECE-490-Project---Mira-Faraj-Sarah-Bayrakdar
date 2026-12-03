import hashlib
import os

import numpy as np
import pytest

from src.model import LABELS, MODEL_REVISION, TorchSegformerPredictor, load_model, validate_model_config


class DummyConfig:
    num_labels = 9
    id2label = {
        0: "Background",
        1: "Bareland",
        2: "Rangeland",
        3: "Developed space",
        4: "Road",
        5: "Tree",
        6: "Water",
        7: "Agriculture land",
        8: "Building",
    }


def test_pinned_revision_and_label_contract():
    assert MODEL_REVISION == "19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6"
    assert LABELS == ("background", "bareland", "rangeland", "developed", "road", "tree", "water", "agriculture", "building")
    validate_model_config(DummyConfig())


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("SATLENS_RUN_MODEL_TEST") != "1", reason="requires downloaded checkpoint")
def test_checkpoint_smoke_is_deterministic():
    import torch

    torch.manual_seed(2026)
    local_model = os.getenv("SATLENS_MODEL_PATH")
    model, processor = load_model("cpu", local_model)
    predictor = TorchSegformerPredictor(model, processor, "cpu")
    yy, xx = np.indices((512, 512))
    tile = np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)[None]
    first = predictor(tile)
    second = predictor(tile)
    assert first.shape == (1, 9, 512, 512)
    assert np.array_equal(first, second)
    checksum = hashlib.sha256(first.argmax(1).astype(np.uint8).tobytes()).hexdigest()
    assert checksum == "a9edf8be9b26b2c2de08e1baa12db1187fbeca32eed0bcdd184cd774897773ba"
    assert np.bincount(first.argmax(1).ravel(), minlength=9).tolist() == [0, 0, 0, 0, 0, 0, 261177, 0, 967]

