from pathlib import Path

import numpy as np

from src.export import file_sha256
from src.onnx_inference import OnnxSegformerPredictor


def test_file_sha256(tmp_path: Path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_onnx_predictor_uses_processor_and_session():
    class Processor:
        def __call__(self, images, return_tensors):
            assert return_tensors == "np"
            return {"pixel_values": np.zeros((len(images), 3, 512, 512), dtype=np.float32)}

    class Value:
        def __init__(self, name): self.name = name

    class Session:
        def get_inputs(self): return [Value("pixel_values")]
        def get_outputs(self): return [Value("logits")]
        def run(self, outputs, feed):
            assert outputs == ["logits"]
            return [np.zeros((feed["pixel_values"].shape[0], 9, 512, 512), dtype=np.float32)]

    predictor = OnnxSegformerPredictor(Session(), Processor())
    result = predictor(np.zeros((2, 512, 512, 3), dtype=np.uint8))
    assert result.shape == (2, 9, 512, 512)
