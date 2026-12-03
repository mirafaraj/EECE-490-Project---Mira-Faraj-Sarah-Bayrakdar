"""Measure tile-level PyTorch/ONNX logit and mask parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .model import TorchSegformerPredictor, load_model
from .onnx_inference import OnnxSegformerPredictor, load_ort_session


def _tile(rgb: np.ndarray, size: int = 512) -> np.ndarray:
    height, width = rgb.shape[:2]
    if height >= size and width >= size:
        row = (height - size) // 2
        col = (width - size) // 2
        return rgb[row : row + size, col : col + size]
    return np.pad(rgb, ((0, max(0, size - height)), (0, max(0, size - width)), (0, 0)), mode="edge")[:size, :size]


def parity(
    dataset_dir: Path,
    model_path: Path,
    onnx_path: Path,
    *,
    sample_count: int = 20,
    provider: str = "CPUExecutionProvider",
) -> dict:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"][:sample_count]
    model, processor = load_model("cpu", model_path)
    torch_predictor = TorchSegformerPredictor(model, processor, "cpu")
    session = load_ort_session(onnx_path, [provider])
    onnx_predictor = OnnxSegformerPredictor(session, processor)
    absolute_sum = 0.0
    element_count = 0
    maximum = 0.0
    equal_pixels = 0
    pixel_count = 0
    per_sample = []
    for sample in samples:
        rgb = np.asarray(Image.open(dataset_dir / sample["image"]).convert("RGB"), dtype=np.uint8)
        batch = _tile(rgb)[None]
        reference = torch_predictor(batch)
        candidate = onnx_predictor(batch)
        difference = np.abs(reference - candidate)
        reference_mask = reference.argmax(axis=1)
        candidate_mask = candidate.argmax(axis=1)
        agreement = float(np.mean(reference_mask == candidate_mask))
        per_sample.append({"sample": sample["id"], "mean_absolute_error": float(difference.mean()), "max_absolute_error": float(difference.max()), "mask_agreement": agreement})
        absolute_sum += float(difference.sum(dtype=np.float64))
        element_count += difference.size
        maximum = max(maximum, float(difference.max()))
        equal_pixels += int(np.sum(reference_mask == candidate_mask))
        pixel_count += reference_mask.size
    return {
        "provider": provider,
        "sample_count": len(samples),
        "tile_shape": [512, 512],
        "mean_absolute_error": absolute_sum / element_count,
        "max_absolute_error": maximum,
        "mask_agreement": equal_pixels / pixel_count,
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--onnx-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    args = parser.parse_args()
    try:
        report = {"status": "ran", **parity(args.dataset_dir, args.model_path, args.onnx_path, sample_count=args.sample_count, provider=args.provider)}
    except Exception as exc:
        report = {"status": "not_runnable", "provider": args.provider, "error": f"{type(exc).__name__}: {exc}"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
