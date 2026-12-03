"""CLI and API for tiled SegFormer inference on images and GeoTIFFs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from .geospatial import (
    class_statistics,
    colorize,
    overlay,
    read_geotiff,
    write_class_geotiff,
    write_statistics,
)
from .model import TorchSegformerPredictor, load_model, write_metadata
from .tiling import tiled_logits


def read_input(path: Path):
    if path.suffix.lower() in {".tif", ".tiff"}:
        rgb, valid, metadata = read_geotiff(path)
        return rgb, valid, metadata
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return rgb, np.ones(rgb.shape[:2], dtype=bool), None


def run(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    device: str = "cpu",
    model_path: str | Path | None = None,
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 2,
    seed: int = 2026,
) -> dict[str, str]:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb, valid, metadata = read_input(input_path)
    model, processor = load_model(device, model_path)
    predictor = TorchSegformerPredictor(model, processor, device)
    logits = tiled_logits(
        rgb,
        predictor,
        tile_size=tile_size,
        overlap=overlap,
        batch_size=batch_size,
    )
    classes = logits.argmax(axis=0).astype(np.uint8)
    classes[~valid] = 0
    stem = input_path.stem
    raw_png = output_dir / f"{stem}_classes.png"
    color_png = output_dir / f"{stem}_color.png"
    overlay_png = output_dir / f"{stem}_overlay.png"
    Image.fromarray(classes).save(raw_png)
    Image.fromarray(colorize(classes, valid)).save(color_png)
    Image.fromarray(overlay(rgb, classes, valid)).save(overlay_png)
    stats_json, stats_csv = write_statistics(
        output_dir / f"{stem}_areas", class_statistics(classes, valid, metadata)
    )
    metadata_json = output_dir / "model_metadata.json"
    write_metadata(metadata_json, model, processor)
    artifacts = {
        "raw_class_png": str(raw_png),
        "color_preview": str(color_png),
        "overlay": str(overlay_png),
        "statistics_json": str(stats_json),
        "statistics_csv": str(stats_csv),
        "model_metadata": str(metadata_json),
    }
    if metadata is not None:
        geotiff = output_dir / f"{stem}_classes.tif"
        write_class_geotiff(geotiff, classes, valid, metadata)
        artifacts["class_geotiff"] = str(geotiff)
    (output_dir / "artifacts.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    return artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="RGB PNG/JPEG or GeoTIFF")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda")
    parser.add_argument("--model-path", type=Path, help="Verified local snapshot created by scripts.download_model")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args.input, args.output_dir, device=args.device, model_path=args.model_path, tile_size=args.tile_size, overlap=args.overlap, batch_size=args.batch_size, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()

