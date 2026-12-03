"""Evaluate one deployment variant with identical tiled inference and cached masks."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluate import FOREGROUND_IDS, MODEL_IGNORE_INDEX, _write_confusion_png, confusion_matrix, load_label, metrics_from_confusion
from .export import file_sha256
from .model import TorchSegformerPredictor, load_model
from .onnx_inference import OnnxSegformerPredictor, load_ort_session
from .tiling import tiled_logits


class PeakRSS:
    def __init__(self) -> None:
        import psutil

        self.process = psutil.Process()
        self.before = self.process.memory_info().rss
        self.peak = self.before
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop_event.set()
        self.thread.join()


def _pairs(dataset_dir: Path) -> list[tuple[dict, Path, Path]]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    pairs = []
    for sample in manifest["samples"]:
        image, label = dataset_dir / sample["image"], dataset_dir / sample["label"]
        if file_sha256(image) != sample["image_sha256"] or file_sha256(label) != sample["label_sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {sample['id']}")
        pairs.append((sample, image, label))
    return pairs


def _predictor(variant: str, model_path: Path, artifact_path: Path | None, provider: str):
    if variant == "pytorch_fp32":
        model, processor = load_model("cpu", model_path)
        return TorchSegformerPredictor(model, processor, "cpu"), processor
    from transformers import SegformerImageProcessor

    if artifact_path is None:
        raise ValueError("ONNX variants require --artifact-path")
    processor = SegformerImageProcessor.from_pretrained(model_path, local_files_only=True)
    session = load_ort_session(artifact_path, [provider])
    return OnnxSegformerPredictor(session, processor), processor


def _write_confusion(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        from .model import LABELS

        writer.writerow(["ground_truth\\prediction", *LABELS])
        for label, row in zip(LABELS, matrix.tolist()):
            writer.writerow([label, *row])


def evaluate_variant(
    dataset_dir: Path,
    output_dir: Path,
    *,
    variant: str,
    model_path: Path,
    artifact_path: Path | None,
    provider: str,
    reference_cache: Path | None,
    tile_size: int = 512,
    overlap: int = 96,
) -> dict:
    import onnxruntime as ort
    import psutil
    import torch

    pairs = _pairs(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "predictions"
    cache_dir.mkdir(exist_ok=True)
    with PeakRSS() as memory:
        started_load = time.perf_counter()
        predictor, _ = _predictor(variant, model_path, artifact_path, provider)
        load_seconds = time.perf_counter() - started_load
        zero = np.zeros((1, tile_size, tile_size, 3), dtype=np.uint8)
        for _ in range(3):
            predictor(zero)
        total = np.zeros((9, 9), dtype=np.int64)
        latencies: list[float] = []
        agreement_pixels = 0
        agreement_total = 0
        per_image = []
        for index, (sample, image_path, label_path) in enumerate(pairs, 1):
            rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
            truth = load_label(label_path)
            started = time.perf_counter()
            logits = tiled_logits(rgb, predictor, tile_size=tile_size, overlap=overlap, batch_size=1)
            latency = time.perf_counter() - started
            prediction = logits.argmax(axis=0).astype(np.uint8)
            Image.fromarray(prediction).save(cache_dir / f"{sample['id']}.png", optimize=True)
            matrix = confusion_matrix(truth, prediction, ignore_values=(MODEL_IGNORE_INDEX,))
            total += matrix
            latencies.append(latency)
            item = {"sample": sample["id"], "latency_seconds": latency}
            if reference_cache is not None:
                reference_path = reference_cache / f"{sample['id']}.png"
                if not reference_path.is_file():
                    raise FileNotFoundError(f"Missing cached PyTorch reference: {reference_path}")
                reference = np.asarray(Image.open(reference_path), dtype=np.uint8)
                valid = truth != MODEL_IGNORE_INDEX
                agreement_pixels += int(np.sum((prediction == reference) & valid))
                agreement_total += int(np.sum(valid))
                item["pixel_agreement_vs_pytorch"] = float(np.mean(prediction[valid] == reference[valid]))
            per_image.append(item)
            print(f"{variant} {index}/{len(pairs)} {sample['id']} {latency:.4f}s", flush=True)

    foreground = metrics_from_confusion(total, FOREGROUND_IDS)
    all_classes = metrics_from_confusion(total, range(9))
    artifact = artifact_path if artifact_path is not None else model_path / "model.safetensors"
    result = {
        "variant": variant,
        "status": "ran",
        "dataset_dir": str(dataset_dir),
        "dataset_manifest_sha256": file_sha256(dataset_dir / "manifest.json"),
        "sample_count": len(pairs),
        "artifact_path": str(artifact),
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": file_sha256(artifact),
        "device": "CPU",
        "provider": "PyTorch CPU" if variant == "pytorch_fp32" else provider,
        "load_seconds": load_seconds,
        "warmup_runs_excluded": 3,
        "tile_size": tile_size,
        "overlap": overlap,
        "batch_size": 1,
        "timing_scope": "RGB already decoded; includes preprocessing, tiled model inference, and logit blending; excludes PNG cache write",
        "latency_median_seconds": statistics.median(latencies),
        "latency_p95_seconds": float(np.percentile(latencies, 95)),
        "latency_mean_seconds": statistics.mean(latencies),
        "peak_rss_bytes": memory.peak,
        "rss_before_bytes": memory.before,
        "peak_rss_delta_bytes": max(0, memory.peak - memory.before),
        "foreground_metrics": foreground,
        "all_class_metrics": all_classes,
        "pixel_agreement_vs_pytorch": agreement_pixels / agreement_total if agreement_total else (1.0 if variant == "pytorch_fp32" else None),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__, "onnxruntime": ort.__version__, "onnxruntime_available_providers": ort.get_available_providers(), "logical_cpu_count": psutil.cpu_count(), "torch_threads": torch.get_num_threads()},
        "per_image": per_image,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_confusion(output_dir / "confusion_matrix.csv", total)
    _write_confusion_png(output_dir / "confusion_matrix.png", total)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("pytorch_fp32", "onnx_fp32", "onnx_fp16", "onnx_int8"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--artifact-path", type=Path)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=96)
    args = parser.parse_args()
    result = evaluate_variant(args.dataset_dir, args.output_dir, variant=args.variant, model_path=args.model_path, artifact_path=args.artifact_path, provider=args.provider, reference_cache=args.reference_cache, tile_size=args.tile_size, overlap=args.overlap)
    print(json.dumps({key: result[key] for key in ("variant", "sample_count", "artifact_bytes", "latency_median_seconds", "latency_p95_seconds", "peak_rss_bytes", "pixel_agreement_vs_pytorch", "foreground_metrics")}, indent=2))


if __name__ == "__main__":
    main()
