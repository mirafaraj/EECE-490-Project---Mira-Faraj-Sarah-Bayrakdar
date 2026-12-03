"""Overlap-tile inference with smooth logit blending."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= 0 or tile_size <= 0:
        raise ValueError("length and tile_size must be positive")
    if not 0 <= overlap < tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def tile_windows(height: int, width: int, tile_size: int, overlap: int) -> Iterator[tuple[int, int]]:
    for row in tile_starts(height, tile_size, overlap):
        for col in tile_starts(width, tile_size, overlap):
            yield row, col


def blend_window(tile_size: int, mode: str = "hann", floor: float = 1e-3) -> np.ndarray:
    if mode == "uniform":
        return np.ones((tile_size, tile_size), dtype=np.float32)
    if mode != "hann":
        raise ValueError(f"Unknown blend mode: {mode}")
    one_d = np.hanning(tile_size).astype(np.float32)
    window = np.outer(one_d, one_d)
    return np.maximum(window, floor).astype(np.float32)


def _padded_tile(image: np.ndarray, row: int, col: int, tile_size: int) -> tuple[np.ndarray, int, int]:
    height, width = image.shape[:2]
    valid_h = min(tile_size, height - row)
    valid_w = min(tile_size, width - col)
    tile = image[row : row + valid_h, col : col + valid_w]
    if valid_h == tile_size and valid_w == tile_size:
        return tile, valid_h, valid_w
    pad = ((0, tile_size - valid_h), (0, tile_size - valid_w), (0, 0))
    return np.pad(tile, pad, mode="edge"), valid_h, valid_w


def tiled_logits(
    image: np.ndarray,
    predictor: Callable[[np.ndarray], np.ndarray],
    *,
    num_classes: int = 9,
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 2,
    blend: str = "hann",
) -> np.ndarray:
    """Infer a HWC RGB image and return CxHxW blended float32 logits."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got {image.shape}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    height, width = image.shape[:2]
    result = np.zeros((num_classes, height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    window = blend_window(tile_size, blend)
    pending: list[tuple[int, int, int, int, np.ndarray]] = []

    def flush() -> None:
        if not pending:
            return
        batch = np.stack([item[4] for item in pending])
        predictions = np.asarray(predictor(batch), dtype=np.float32)
        expected = (len(pending), num_classes, tile_size, tile_size)
        if predictions.shape != expected:
            raise ValueError(f"Predictor returned {predictions.shape}; expected {expected}")
        for logits, (row, col, valid_h, valid_w, _) in zip(predictions, pending):
            local_weight = window[:valid_h, :valid_w]
            result[:, row : row + valid_h, col : col + valid_w] += logits[:, :valid_h, :valid_w] * local_weight
            weights[row : row + valid_h, col : col + valid_w] += local_weight
        pending.clear()

    for row, col in tile_windows(height, width, tile_size, overlap):
        tile, valid_h, valid_w = _padded_tile(image, row, col, tile_size)
        pending.append((row, col, valid_h, valid_w, tile))
        if len(pending) == batch_size:
            flush()
    flush()
    if np.any(weights <= 0):
        raise RuntimeError("Tiling left uncovered pixels")
    result /= weights[np.newaxis, ...]
    return result

