"""Drive-safe, resumable helpers for the final Colab deployment study.

Heavy inference is only performed when ``run_resumable_variant`` is called from
the notebook.  Manifest validation and result aggregation are lightweight.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path


# Keep manifest verification independent of the ML/image stack. This lets the
# dataset gate run even when Colab has already loaded its own Pillow or Torch.
LABELS = ("background", "bareland", "rangeland", "developed", "road", "tree", "water", "agriculture", "building")
FOREGROUND_IDS = tuple(range(1, 9))
MODEL_IGNORE_INDEX = 255


CORE_VARIANTS = ("pytorch_fp32", "onnx_fp32", "onnx_int8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: object) -> None:
    """Write JSON atomically so an interrupted Colab runtime cannot corrupt it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_verified_manifest(dataset_dir: Path, *, expected_count: int, require_labels: bool) -> dict:
    """Verify membership, file sizes, and SHA-256 hashes from a dataset manifest."""
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    if manifest.get("sample_count") != expected_count or len(samples) != expected_count:
        raise ValueError(f"Expected {expected_count} samples in {manifest_path}, found {len(samples)}")
    seen: set[str] = set()
    for sample in samples:
        sample_id = sample["id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate sample id: {sample_id}")
        seen.add(sample_id)
        roles = (("image", "image_sha256", "image_bytes"),)
        if require_labels:
            roles += (("label", "label_sha256", "label_bytes"),)
        for relative_key, hash_key, bytes_key in roles:
            path = dataset_dir / sample[relative_key]
            if not path.is_file():
                raise FileNotFoundError(path)
            if bytes_key in sample and path.stat().st_size != sample[bytes_key]:
                raise ValueError(f"Size mismatch: {path}")
            if file_sha256(path) != sample[hash_key]:
                raise ValueError(f"Checksum mismatch: {path}")
    return manifest


def verify_dataset_gate(validation_dir: Path, calibration_dir: Path, *, calibration_count: int = 32, validation_count: int = 269) -> dict:
    """Require the exact 269 validation pairs and disjoint training-only calibration set."""
    validation = load_verified_manifest(validation_dir, expected_count=validation_count, require_labels=True)
    calibration = load_verified_manifest(calibration_dir, expected_count=calibration_count, require_labels=False)
    validation_ids = {item["id"] for item in validation["samples"]}
    calibration_ids = {item["id"] for item in calibration["samples"]}
    overlap = sorted(validation_ids & calibration_ids)
    if overlap:
        raise ValueError(f"Calibration/validation overlap: {overlap[:5]}")
    if any(item.get("split_role") != "checkpoint_author_training_calibration_only" for item in calibration["samples"]):
        raise ValueError("Every calibration sample must be marked training-only")
    return {
        "validation_count": len(validation_ids),
        "calibration_count": len(calibration_ids),
        "disjoint": True,
        "validation_manifest_sha256": file_sha256(Path(validation_dir) / "manifest.json"),
        "calibration_manifest_sha256": file_sha256(Path(calibration_dir) / "manifest.json"),
    }


def _record_path(output_dir: Path, sample_id: str) -> Path:
    return Path(output_dir) / "records" / f"{sample_id}.json"


def valid_cached_record(output_dir: Path, sample: dict, artifact_sha256: str) -> dict | None:
    """Return a completed record only when its inputs, artifact, and mask still match."""
    import numpy as np
    from PIL import Image

    path = _record_path(output_dir, sample["id"])
    mask_path = Path(output_dir) / "predictions" / f"{sample['id']}.png"
    if not path.is_file() or not mask_path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "sample_id": sample["id"],
            "image_sha256": sample["image_sha256"],
            "label_sha256": sample["label_sha256"],
            "artifact_sha256": artifact_sha256,
        }
        if any(record.get(key) != value for key, value in expected.items()):
            return None
        if file_sha256(mask_path) != record.get("prediction_sha256"):
            return None
        with Image.open(mask_path) as image:
            if list(image.size[::-1]) != record.get("shape"):
                return None
        if np.asarray(record.get("confusion", [])).shape != (9, 9):
            return None
        return record
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _write_confusion_csv(path: Path, matrix: np.ndarray) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ground_truth\\prediction", *LABELS])
        for label, row in zip(LABELS, matrix.tolist()):
            writer.writerow([label, *row])


def aggregate_records(
    dataset_dir: Path,
    output_dir: Path,
    *,
    variant: str,
    artifact_path: Path,
    provider: str,
    expected_count: int,
    reference_dir: Path | None = None,
) -> dict:
    """Aggregate complete cached records and create final evidence artifacts."""
    import numpy as np

    from .evaluate import _write_confusion_png, metrics_from_confusion

    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    artifact_sha = file_sha256(artifact_path)
    records = []
    for sample in manifest["samples"][:expected_count]:
        record = valid_cached_record(output_dir, sample, artifact_sha)
        if record is None:
            raise RuntimeError(f"Incomplete or stale cache for {variant}: {sample['id']}")
        records.append(record)
    total = sum((np.asarray(item["confusion"], dtype=np.int64) for item in records), np.zeros((9, 9), dtype=np.int64))
    latencies = [float(item["latency_seconds"]) for item in records]
    agreement_match = sum(int(item.get("agreement_match", 0)) for item in records)
    agreement_total = sum(int(item.get("agreement_total", 0)) for item in records)
    result = {
        "variant": variant,
        "status": "ran",
        "sample_count": len(records),
        "dataset_manifest_sha256": file_sha256(dataset_dir / "manifest.json"),
        "artifact_path": str(artifact_path),
        "artifact_bytes": artifact_path.stat().st_size,
        "artifact_sha256": artifact_sha,
        "device": "CPU",
        "provider": provider,
        "tile_size": records[0]["tile_size"],
        "overlap": records[0]["overlap"],
        "batch_size": 1,
        "timing_scope": "decoded RGB to full-resolution mask; preprocessing, tiled inference, and blending included; Drive writes excluded",
        "latency_median_seconds": statistics.median(latencies),
        "latency_p95_seconds": float(np.percentile(latencies, 95)),
        "latency_mean_seconds": statistics.mean(latencies),
        "peak_rss_bytes": max(int(item.get("peak_rss_bytes", 0)) for item in records),
        "peak_rss_delta_bytes": max(int(item.get("peak_rss_delta_bytes", 0)) for item in records),
        "foreground_metrics": metrics_from_confusion(total, FOREGROUND_IDS),
        "all_class_metrics": metrics_from_confusion(total, range(9)),
        "pixel_agreement_vs_pytorch": agreement_match / agreement_total if agreement_total else (1.0 if variant == "pytorch_fp32" else None),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "per_image": records,
    }
    atomic_write_json(output_dir / "metrics.json", result)
    _write_confusion_csv(output_dir / "confusion_matrix.csv", total)
    _write_confusion_png(output_dir / "confusion_matrix.png", total)
    _write_qualitative_examples(dataset_dir, output_dir, records)
    return result


def _write_qualitative_examples(dataset_dir: Path, output_dir: Path, records: list[dict]) -> None:
    """Create deterministic best/worst panels from cached masks; no inference is performed."""
    import numpy as np
    from PIL import Image

    from .evaluate import _failure_category, _panel, load_label

    manifest = json.loads((Path(dataset_dir) / "manifest.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in manifest["samples"]}
    ranked = sorted(records, key=lambda item: (item["foreground_miou"], item["sample_id"]))
    chosen = [("failure", item) for item in ranked[:5]] + [("success", item) for item in ranked[-3:]]
    examples = Path(output_dir) / "qualitative_examples"
    examples.mkdir(parents=True, exist_ok=True)
    index = []
    for rank, (kind, record) in enumerate(chosen, 1):
        sample = by_id[record["sample_id"]]
        rgb = np.asarray(Image.open(Path(dataset_dir) / sample["image"]).convert("RGB"), dtype=np.uint8)
        truth = load_label(Path(dataset_dir) / sample["label"])
        prediction = np.asarray(Image.open(Path(output_dir) / "predictions" / f"{record['sample_id']}.png"), dtype=np.uint8)
        category = _failure_category(np.asarray(record["confusion"], dtype=np.int64)) if kind == "failure" else "highest foreground mIoU"
        name = f"{kind}_{rank:02d}_{record['sample_id']}.png"
        _panel(examples / name, rgb, truth, prediction, f"{kind}: {category}; mIoU={record['foreground_miou']:.4f}")
        index.append({"kind": kind, "selection": "five lowest or three highest foreground mIoU; stable id tie-break", "category": category, "sample_id": record["sample_id"], "foreground_miou": record["foreground_miou"], "file": name})
    atomic_write_json(examples / "index.json", index)


def run_resumable_variant(
    dataset_dir: Path,
    output_dir: Path,
    *,
    variant: str,
    model_path: Path,
    artifact_path: Path,
    provider: str = "CPUExecutionProvider",
    reference_dir: Path | None = None,
    tile_size: int = 512,
    overlap: int = 96,
    limit: int = 269,
) -> dict:
    """Run only unfinished samples, committing a validated record after every image."""
    import numpy as np
    from PIL import Image

    from .deployment_evaluate import PeakRSS, _predictor
    from .evaluate import confusion_matrix, load_label, metrics_from_confusion
    from .tiling import tiled_logits

    if variant not in CORE_VARIANTS:
        raise ValueError(f"Core Colab variant required, got {variant}")
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"][:limit]
    artifact_sha = file_sha256(artifact_path)
    pending = [sample for sample in samples if valid_cached_record(output_dir, sample, artifact_sha) is None]
    output_dir.mkdir(parents=True, exist_ok=True)
    if pending:
        predictor, _ = _predictor(variant, model_path, None if variant == "pytorch_fp32" else artifact_path, provider)
        warmup = np.zeros((1, tile_size, tile_size, 3), dtype=np.uint8)
        for _ in range(3):
            predictor(warmup)
        for completed, sample in enumerate(pending, 1):
            rgb = np.asarray(Image.open(dataset_dir / sample["image"]).convert("RGB"), dtype=np.uint8)
            truth = load_label(dataset_dir / sample["label"])
            with PeakRSS() as memory:
                started = time.perf_counter()
                logits = tiled_logits(rgb, predictor, tile_size=tile_size, overlap=overlap, batch_size=1)
                latency = time.perf_counter() - started
            prediction = logits.argmax(axis=0).astype(np.uint8)
            mask_path = output_dir / "predictions" / f"{sample['id']}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(mask_path)
            matrix = confusion_matrix(truth, prediction, ignore_values=(MODEL_IGNORE_INDEX,))
            item_metrics = metrics_from_confusion(matrix, FOREGROUND_IDS)
            record = {
                "sample_id": sample["id"], "image_sha256": sample["image_sha256"], "label_sha256": sample["label_sha256"],
                "artifact_sha256": artifact_sha, "prediction_sha256": file_sha256(mask_path), "shape": list(prediction.shape),
                "tile_size": tile_size, "overlap": overlap, "latency_seconds": latency,
                "peak_rss_bytes": memory.peak, "peak_rss_delta_bytes": max(0, memory.peak - memory.before),
                "foreground_miou": item_metrics["miou"], "confusion": matrix.tolist(),
            }
            if reference_dir is not None:
                reference = np.asarray(Image.open(Path(reference_dir) / "predictions" / f"{sample['id']}.png"), dtype=np.uint8)
                valid = truth != MODEL_IGNORE_INDEX
                record["agreement_match"] = int(np.sum((prediction == reference) & valid))
                record["agreement_total"] = int(np.sum(valid))
            atomic_write_json(_record_path(output_dir, sample["id"]), record)
            atomic_write_json(output_dir / "progress.json", {"variant": variant, "completed": len(samples) - len(pending) + completed, "total": len(samples), "last_sample": sample["id"], "updated_unix": time.time()})
            print(f"{variant}: saved {completed}/{len(pending)} pending ({sample['id']})", flush=True)
    return aggregate_records(dataset_dir, output_dir, variant=variant, artifact_path=artifact_path, provider=("PyTorch CPU" if variant == "pytorch_fp32" else provider), expected_count=len(samples), reference_dir=reference_dir)
