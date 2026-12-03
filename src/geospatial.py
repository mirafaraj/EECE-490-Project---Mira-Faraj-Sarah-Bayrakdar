"""Raster I/O and geospatially safe result exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import LABELS
from .preprocess import to_rgb_uint8

PALETTE = np.array(
    [
        [0, 0, 0],
        [210, 180, 140],
        [189, 183, 107],
        [190, 80, 80],
        [128, 128, 128],
        [34, 139, 34],
        [30, 144, 255],
        [255, 215, 0],
        [220, 20, 60],
    ],
    dtype=np.uint8,
)


def read_geotiff(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import rasterio

    with rasterio.open(path) as source:
        if source.count == 2:
            raise ValueError("Two-band GeoTIFF has no unambiguous RGB conversion")
        data = source.read(indexes=list(range(1, min(source.count, 3) + 1)))
        valid = source.dataset_mask() > 0
        metadata = {
            "profile": source.profile.copy(),
            "crs": source.crs,
            "transform": source.transform,
            "bounds": source.bounds,
            "resolution": source.res,
            "width": source.width,
            "height": source.height,
        }
    return to_rgb_uint8(data), valid, metadata


def write_class_geotiff(path: str | Path, classes: np.ndarray, valid: np.ndarray, metadata: dict[str, Any]) -> None:
    import rasterio

    if classes.shape != (metadata["height"], metadata["width"]):
        raise ValueError("Class map dimensions do not match the source raster")
    output = classes.astype(np.uint8, copy=True)
    output[~valid] = 255
    profile = metadata["profile"].copy()
    profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=255,
        compress="deflate",
        width=metadata["width"],
        height=metadata["height"],
        transform=metadata["transform"],
        crs=metadata["crs"],
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as target:
        target.write(output, 1)
        target.write_colormap(1, {index: tuple(map(int, color)) + (255,) for index, color in enumerate(PALETTE)})


def colorize(classes: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    if classes.min(initial=0) < 0 or classes.max(initial=0) >= len(PALETTE):
        raise ValueError("Class map contains an unknown class ID")
    result = PALETTE[classes]
    if valid is not None:
        result = result.copy()
        result[~valid] = 0
    return result


def overlay(rgb: np.ndarray, classes: np.ndarray, valid: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colors = colorize(classes, valid).astype(np.float32)
    result = np.rint((1.0 - alpha) * rgb.astype(np.float32) + alpha * colors).clip(0, 255).astype(np.uint8)
    result[~valid] = 0
    return result


def square_meters_per_pixel(metadata: dict[str, Any]) -> float | None:
    """Return pixel area only for a projected CRS with known linear units."""
    crs = metadata.get("crs")
    if crs is None or not crs.is_projected:
        return None
    try:
        factor = float(crs.linear_units_factor[-1])
    except (AttributeError, TypeError, ValueError):
        return None
    transform = metadata["transform"]
    native_area = abs(transform.a * transform.e - transform.b * transform.d)
    return native_area * factor * factor


def class_statistics(classes: np.ndarray, valid: np.ndarray, metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    area_per_pixel = square_meters_per_pixel(metadata) if metadata else None
    rows = []
    valid_total = int(valid.sum())
    for class_id, label in enumerate(LABELS):
        count = int(np.count_nonzero((classes == class_id) & valid))
        rows.append(
            {
                "class_id": class_id,
                "label": label,
                "pixel_count": count,
                "fraction_of_valid_pixels": count / valid_total if valid_total else 0.0,
                "area_square_meters": count * area_per_pixel if area_per_pixel is not None else None,
            }
        )
    return rows


def write_statistics(prefix: str | Path, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    prefix = Path(prefix)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path

