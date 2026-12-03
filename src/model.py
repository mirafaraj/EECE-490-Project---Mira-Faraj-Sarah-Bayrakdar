"""Pinned SatLens checkpoint loading and metadata validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MODEL_ID = "boehnen/satlens-segformer"
MODEL_REVISION = "19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6"
WEIGHTS_SHA256 = "68f1c70396d3e1b5a9b752408cadbafa90c655da816564ce7d9646b112392ac0"
WEIGHTS_BYTES = 14_891_980

LABELS = (
    "background",
    "bareland",
    "rangeland",
    "developed",
    "road",
    "tree",
    "water",
    "agriculture",
    "building",
)

UPSTREAM_LABELS = (
    "Background",
    "Bareland",
    "Rangeland",
    "Developed space",
    "Road",
    "Tree",
    "Water",
    "Agriculture land",
    "Building",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_model_config(config: Any) -> None:
    """Fail fast if the pinned repository no longer has the expected semantics."""
    if int(config.num_labels) != len(LABELS):
        raise ValueError(f"Expected 9 labels, found {config.num_labels}")
    actual = tuple(str(config.id2label[i]) for i in range(len(LABELS)))
    if actual != UPSTREAM_LABELS:
        raise ValueError(f"Unexpected upstream labels: {actual!r}")


def load_model(device: str = "cpu", model_path: str | Path | None = None):
    """Load model and processor from the immutable Hugging Face revision."""
    try:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except ImportError as exc:  # pragma: no cover - exercised in configured environment
        raise RuntimeError("Install requirements.txt before loading the model") from exc

    source = Path(model_path) if model_path is not None else MODEL_ID
    if isinstance(source, Path):
        weights = source / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing checkpoint weights: {weights}")
        actual_size = weights.stat().st_size
        actual_hash = sha256_file(weights)
        if actual_size != WEIGHTS_BYTES or actual_hash != WEIGHTS_SHA256:
            raise ValueError(f"Checkpoint verification failed: bytes={actual_size}, sha256={actual_hash}")
        load_kwargs = {"local_files_only": True}
    else:
        load_kwargs = {"revision": MODEL_REVISION}
    processor = SegformerImageProcessor.from_pretrained(source, **load_kwargs)
    model = SegformerForSemanticSegmentation.from_pretrained(source, **load_kwargs)
    validate_model_config(model.config)
    model.eval().to(device)
    return model, processor


def model_metadata(model: Any, processor: Any) -> dict[str, Any]:
    """Return professor-facing, JSON-serializable checkpoint evidence."""
    config = model.config
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "weights_bytes": WEIGHTS_BYTES,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "num_labels": int(config.num_labels),
        "id2label": {str(i): config.id2label[i] for i in range(config.num_labels)},
        "processor": {
            "do_resize": processor.do_resize,
            "size": processor.size,
            "do_rescale": processor.do_rescale,
            "rescale_factor": processor.rescale_factor,
            "do_normalize": processor.do_normalize,
            "image_mean": processor.image_mean,
            "image_std": processor.image_std,
            "do_reduce_labels": processor.do_reduce_labels,
        },
        "config": config.to_dict(),
    }


def write_metadata(path: str | Path, model: Any, processor: Any) -> None:
    Path(path).write_text(json.dumps(model_metadata(model, processor), indent=2), encoding="utf-8")


class TorchSegformerPredictor:
    """Callable adapter returning full-tile NCHW logits for uint8 RGB tiles."""

    def __init__(self, model: Any, processor: Any, device: str = "cpu") -> None:
        self.model = model
        self.processor = processor
        self.device = device

    def __call__(self, tiles):
        import numpy as np
        import torch
        import torch.nn.functional as functional

        inputs = self.processor(images=[tile for tile in tiles], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            logits = self.model(pixel_values=pixel_values).logits
            logits = functional.interpolate(
                logits,
                size=(tiles.shape[1], tiles.shape[2]),
                mode="bilinear",
                align_corners=False,
            )
        return np.asarray(logits.cpu(), dtype=np.float32)

