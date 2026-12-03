"""ONNX Runtime predictor compatible with the shared tiled-logit engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class OnnxSegformerPredictor:
    def __init__(self, session: Any, processor: Any) -> None:
        self.session = session
        self.processor = processor
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def __call__(self, tiles: np.ndarray) -> np.ndarray:
        inputs = self.processor(images=[tile for tile in tiles], return_tensors="np")
        pixel_values = np.asarray(inputs["pixel_values"], dtype=np.float32)
        logits = self.session.run([self.output_name], {self.input_name: pixel_values})[0]
        return np.asarray(logits, dtype=np.float32)


def load_ort_session(model_path: str | Path, providers: list[str] | None = None, *, intra_op_threads: int = 0):
    import onnxruntime as ort

    requested = providers or ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    missing = [provider for provider in requested if provider not in available]
    if missing:
        raise RuntimeError(f"Requested providers unavailable: {missing}; available={sorted(available)}")
    options = ort.SessionOptions()
    if intra_op_threads > 0:
        options.intra_op_num_threads = intra_op_threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=requested)
