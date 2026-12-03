"""SegFormer-only RGB to full-resolution class mask and statistics interface."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .model import LABELS, TorchSegformerPredictor, load_model
from .onnx_inference import OnnxSegformerPredictor, load_ort_session
from .tiling import tiled_logits


def segment_rgb(
    rgb: np.ndarray,
    predictor: Any,
    *,
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 1,
) -> tuple[np.ndarray, dict]:
    """Return the exact-HxW class mask and JSON-safe pixel statistics."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 uint8 array")
    started = time.perf_counter()
    logits = tiled_logits(image, predictor, tile_size=tile_size, overlap=overlap, batch_size=batch_size)
    mask = logits.argmax(axis=0).astype(np.uint8)
    elapsed = time.perf_counter() - started
    counts = np.bincount(mask.reshape(-1), minlength=len(LABELS))
    total = int(mask.size)
    statistics = {
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
        "inference_seconds": elapsed,
        "classes": [
            {"id": index, "label": label, "pixel_count": int(counts[index]), "pixel_fraction": float(counts[index] / total)}
            for index, label in enumerate(LABELS)
        ],
    }
    return mask, statistics


def build_predictor(runtime: str, model_path: Path, artifact_path: Path | None = None, *, provider: str = "CPUExecutionProvider"):
    if runtime == "pytorch_fp32":
        model, processor = load_model("cpu", model_path)
        return TorchSegformerPredictor(model, processor, "cpu")
    if runtime not in {"onnx_fp32", "onnx_int8"}:
        raise ValueError("runtime must be pytorch_fp32, onnx_fp32, or onnx_int8")
    if artifact_path is None:
        raise ValueError("ONNX runtimes require artifact_path")
    from transformers import SegformerImageProcessor

    processor = SegformerImageProcessor.from_pretrained(model_path, local_files_only=True)
    return OnnxSegformerPredictor(load_ort_session(artifact_path, [provider]), processor)


def save_result(mask: np.ndarray, statistics: dict, mask_path: Path, statistics_path: Path) -> None:
    from PIL import Image

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(mask_path)
    statistics_path.write_text(json.dumps(statistics, indent=2), encoding="utf-8")
