"""Honest evaluation utilities and CLI for the unchanged SatLens checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .geospatial import colorize, overlay
from .model import LABELS, TorchSegformerPredictor, load_model
from .tiling import tiled_logits


FOREGROUND_IDS = tuple(range(1, 9))
BACKGROUND_ID = 0
MODEL_IGNORE_INDEX = 255


def confusion_matrix(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    num_classes: int = 9,
    ignore_values: Iterable[int] = (),
) -> np.ndarray:
    """Return rows=ground truth, columns=prediction confusion counts."""
    truth = np.asarray(ground_truth).reshape(-1)
    pred = np.asarray(prediction).reshape(-1)
    if truth.shape != pred.shape:
        raise ValueError(f"Shape mismatch: ground_truth={truth.shape}, prediction={pred.shape}")
    valid = (truth >= 0) & (truth < num_classes) & (pred >= 0) & (pred < num_classes)
    for value in ignore_values:
        valid &= truth != value
    encoded = truth[valid].astype(np.int64) * num_classes + pred[valid].astype(np.int64)
    return np.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_confusion(matrix: np.ndarray, class_ids: Iterable[int] = range(9)) -> dict:
    matrix = np.asarray(matrix, dtype=np.int64)
    ids = tuple(int(value) for value in class_ids)
    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    denom_f1 = 2 * tp + (predicted - tp) + (support - tp)
    f1 = np.divide(2 * tp, denom_f1, out=np.full_like(tp, np.nan), where=denom_f1 > 0)
    selected_iou = np.asarray([iou[i] for i in ids], dtype=float)
    selected_f1 = np.asarray([f1[i] for i in ids], dtype=float)
    selected_support = float(sum(support[i] for i in ids))
    selected_correct = float(sum(tp[i] for i in ids))
    return {
        "class_ids": list(ids),
        "miou": float(np.nanmean(selected_iou)),
        "macro_f1": float(np.nanmean(selected_f1)),
        "pixel_accuracy": selected_correct / selected_support if selected_support else None,
        "per_class": [
            {
                "id": index,
                "label": LABELS[index],
                "iou": None if np.isnan(iou[index]) else float(iou[index]),
                "f1": None if np.isnan(f1[index]) else float(f1[index]),
                "support_pixels": int(support[index]),
                "predicted_pixels": int(predicted[index]),
            }
            for index in ids
        ],
    }


def load_label(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        label = np.asarray(image)
    if label.ndim == 3:
        label = label[..., 0]
    values = set(int(value) for value in np.unique(label))
    if not values.issubset(set(range(9)) | {MODEL_IGNORE_INDEX}):
        raise ValueError(f"Unexpected label values in {path}: {sorted(values)}")
    return label.astype(np.uint8)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values), percentile))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_confusion_csv(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ground_truth\\prediction", *LABELS])
        for label, row in zip(LABELS, matrix.tolist()):
            writer.writerow([label, *row])


def _write_confusion_png(path: Path, matrix: np.ndarray) -> None:
    """Write a dependency-free row-normalized confusion heatmap."""
    from PIL import ImageDraw, ImageFont

    cell, left, top = 76, 145, 95
    canvas = Image.new("RGB", (left + cell * 9 + 20, top + cell * 9 + 20), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    row_sum = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sum, out=np.zeros_like(matrix, dtype=float), where=row_sum > 0)
    for row in range(9):
        draw.text((5, top + row * cell + 28), f"{row}: {LABELS[row]}", fill="black", font=font)
        for col in range(9):
            value = normalized[row, col]
            intensity = int(round(255 * (1 - value)))
            fill = (intensity, intensity, 255)
            x0, y0 = left + col * cell, top + row * cell
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=fill, outline=(120, 120, 120))
            draw.text((x0 + 6, y0 + 20), f"{100 * value:.1f}%", fill="black", font=font)
            draw.text((x0 + 6, y0 + 38), f"n={matrix[row, col]}", fill="black", font=font)
    for col, label in enumerate(LABELS):
        draw.text((left + col * cell + 4, 8), f"{col}: {label}", fill="black", font=font)
    draw.text((5, 48), "Rows: ground truth; columns: prediction; values normalized by GT class", fill="black", font=font)
    canvas.save(path)


def _panel(path: Path, rgb: np.ndarray, truth: np.ndarray, pred: np.ndarray, title: str) -> None:
    from PIL import ImageDraw

    height, width = rgb.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    panels = [
        Image.fromarray(rgb).resize(size),
        Image.fromarray(colorize(truth, truth != MODEL_IGNORE_INDEX)).resize(size, Image.Resampling.NEAREST),
        Image.fromarray(colorize(pred, truth != MODEL_IGNORE_INDEX)).resize(size, Image.Resampling.NEAREST),
        Image.fromarray(overlay(rgb, pred, truth != MODEL_IGNORE_INDEX)).resize(size),
    ]
    header = 42
    canvas = Image.new("RGB", (size[0] * 2, size[1] * 2 + header), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill="black")
    draw.text((8, 22), "input | ground truth | prediction | overlay", fill="black")
    for index, image in enumerate(panels):
        canvas.paste(image, ((index % 2) * size[0], header + (index // 2) * size[1]))
    canvas.save(path)


def _failure_category(matrix: np.ndarray) -> str:
    candidates = [
        (4, 3, "road confused with developed space"),
        (7, 2, "agriculture confused with rangeland"),
        (8, 3, "building confused with developed space"),
        (5, 2, "tree confused with rangeland"),
        (6, 0, "water missed as background"),
        (8, 0, "building missed as background"),
        (0, 3, "background leakage into developed space"),
    ]
    scored = [(int(matrix[a, b]), label) for a, b, label in candidates]
    count, label = max(scored)
    if count > 0:
        return label
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    row, col = np.unravel_index(int(off_diagonal.argmax()), off_diagonal.shape)
    return f"{LABELS[row]} confused with {LABELS[col]}"


@dataclass
class PairResult:
    name: str
    region: str
    miou: float
    macro_f1: float
    pixel_accuracy: float | None
    elapsed_seconds: float
    category: str
    rgb: np.ndarray
    truth: np.ndarray
    prediction: np.ndarray
    confusion: np.ndarray


def _read_pairs(dataset_dir: Path) -> list[tuple[Path, Path, str]]:
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pairs = []
        for item in manifest["samples"]:
            image = dataset_dir / item["image"]
            label = dataset_dir / item["label"]
            if _sha256(image) != item["image_sha256"] or _sha256(label) != item["label_sha256"]:
                raise ValueError(f"Checksum mismatch for {item['id']}")
            pairs.append((image, label, item["region"]))
        return pairs
    images = {path.name: path for path in (dataset_dir / "images").glob("*.tif")}
    labels = {path.name: path for path in (dataset_dir / "labels").glob("*.tif")}
    names = sorted(images.keys() & labels.keys())
    return [(images[name], labels[name], name.rsplit("_", 1)[0]) for name in names]


def evaluate(
    dataset_dir: Path,
    output_dir: Path,
    *,
    model_path: Path,
    device: str = "cpu",
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 2,
) -> dict:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = output_dir / "examples"
    examples_dir.mkdir(exist_ok=True)
    pairs = _read_pairs(dataset_dir)
    if not pairs:
        raise ValueError(f"No image/label pairs found under {dataset_dir}")
    load_started = time.perf_counter()
    model, processor = load_model(device, model_path)
    model_load_seconds = time.perf_counter() - load_started
    predictor = TorchSegformerPredictor(model, processor, device)

    warmup = np.zeros((1, tile_size, tile_size, 3), dtype=np.uint8)
    for _ in range(5):
        predictor(warmup)
    tile_times = []
    for _ in range(30):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        predictor(warmup)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        tile_times.append(time.perf_counter() - started)

    total = np.zeros((9, 9), dtype=np.int64)
    results: list[PairResult] = []
    observed_values: set[int] = set()
    for image_path, label_path, region in pairs:
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        truth = load_label(label_path)
        if truth.shape != rgb.shape[:2]:
            raise ValueError(f"Image/label shape mismatch for {image_path.name}")
        observed_values.update(int(value) for value in np.unique(truth))
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        logits = tiled_logits(rgb, predictor, tile_size=tile_size, overlap=overlap, batch_size=batch_size)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        prediction = logits.argmax(axis=0).astype(np.uint8)
        matrix = confusion_matrix(truth, prediction, ignore_values=(MODEL_IGNORE_INDEX,))
        total += matrix
        foreground = metrics_from_confusion(matrix, FOREGROUND_IDS)
        results.append(
            PairResult(
                name=image_path.stem,
                region=region,
                miou=foreground["miou"],
                macro_f1=foreground["macro_f1"],
                pixel_accuracy=foreground["pixel_accuracy"],
                elapsed_seconds=elapsed,
                category=_failure_category(matrix),
                rgb=rgb,
                truth=truth,
                prediction=prediction,
                confusion=matrix,
            )
        )

    foreground = metrics_from_confusion(total, FOREGROUND_IDS)
    all_classes = metrics_from_confusion(total, range(9))
    latencies = [item.elapsed_seconds for item in results]
    timing = {
        "device": device,
        "model_load_seconds": model_load_seconds,
        "warmup_runs_excluded": 5,
        "tile_512_batch1_runs": 30,
        "tile_512_batch1_median_seconds": statistics.median(tile_times),
        "tile_512_batch1_p95_seconds": _percentile(tile_times, 95),
        "full_image_count": len(results),
        "full_image_median_seconds": statistics.median(latencies),
        "full_image_p95_seconds": _percentile(latencies, 95),
        "full_image_mean_seconds": statistics.mean(latencies),
        "timing_scope": "preprocessed model inference for tile benchmark; tiled inference plus blending for full images; image decoding excluded",
    }
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    _write_confusion_csv(output_dir / "confusion_matrix.csv", total)
    _write_confusion_png(output_dir / "confusion_matrix.png", total)

    ordered = sorted(results, key=lambda item: (item.miou, item.name))
    successes = list(reversed(ordered[-3:]))
    failures = ordered[:5]
    example_index = {"selection": "top 3 and bottom 5 by per-image foreground mIoU; categories use dominant predefined confusion", "successes": [], "failures": []}
    for group, selected in (("successes", successes), ("failures", failures)):
        for index, item in enumerate(selected, 1):
            prefix = "success" if group == "successes" else "failure"
            filename = f"{prefix}_{index}_{item.name}.png"
            title = f"{item.name} | region={item.region} | mIoU={item.miou:.4f} | {item.category}"
            _panel(examples_dir / filename, item.rgb, item.truth, item.prediction, title)
            example_index[group].append({"sample": item.name, "region": item.region, "miou": item.miou, "category": item.category, "artifact": f"examples/{filename}"})
    (output_dir / "examples.json").write_text(json.dumps(example_index, indent=2), encoding="utf-8")

    per_image = [
        {"sample": item.name, "region": item.region, "foreground_miou": item.miou, "foreground_macro_f1": item.macro_f1, "foreground_pixel_accuracy": item.pixel_accuracy, "elapsed_seconds": item.elapsed_seconds, "failure_category": item.category}
        for item in results
    ]
    report = {
        "protocol": {
            "dataset": "OpenEarthMap v1 checkpoint-author validation subset",
            "ground_truth_mapping": {str(i): label for i, label in enumerate(LABELS)},
            "observed_ground_truth_values": sorted(observed_values),
            "native_background": 0,
            "native_ignore_index": None,
            "model_loss_ignore_index": MODEL_IGNORE_INDEX,
            "headline_metric_classes": list(FOREGROUND_IDS),
            "headline_metric_note": "Foreground classes 1-8, matching the SatLens notebook. Background 0 is a real class, not an ignore label; all-class metrics are also reported.",
            "tile_size": tile_size,
            "overlap": overlap,
            "batch_size": batch_size,
        },
        "foreground_metrics": foreground,
        "all_class_metrics": all_classes,
        "timing": timing,
        "environment": environment,
        "per_image": per_image,
        "gpu_timing": None if not torch.cuda.is_available() else "Run this CLI with --device cuda to measure actual GPU timing; CPU invocation does not estimate it.",
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase3_openearthmap"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    report = evaluate(args.dataset_dir, args.output_dir, model_path=args.model_path, device=args.device, tile_size=args.tile_size, overlap=args.overlap, batch_size=args.batch_size)
    print(json.dumps({"foreground_metrics": report["foreground_metrics"], "timing": report["timing"]}, indent=2))


if __name__ == "__main__":
    main()
