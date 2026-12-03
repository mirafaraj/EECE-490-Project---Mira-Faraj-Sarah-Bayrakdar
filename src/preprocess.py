"""Input conversion rules used before the pinned HF processor."""

from __future__ import annotations

import numpy as np


def to_rgb_uint8(array: np.ndarray) -> np.ndarray:
    """Convert CHW or HW image data to HWC uint8 RGB without scene stretching.

    uint16 is mapped by its full numeric range. Floating inputs in [0, 1] are
    rescaled; other floating inputs are interpreted as [0, 255].
    """
    data = np.asarray(array)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise ValueError(f"Expected HW or CHW data, got shape {data.shape}")
    if data.shape[0] == 1:
        data = np.repeat(data, 3, axis=0)
    elif data.shape[0] >= 3:
        data = data[:3]
    else:
        raise ValueError("Two-band input has no unambiguous RGB conversion")

    if data.dtype == np.uint8:
        converted = data
    elif np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        converted = np.clip((data.astype(np.float32) - info.min) * (255.0 / (info.max - info.min)), 0, 255)
        converted = np.rint(converted).astype(np.uint8)
    elif np.issubdtype(data.dtype, np.floating):
        finite = data[np.isfinite(data)]
        scale = 255.0 if finite.size and finite.min() >= 0 and finite.max() <= 1 else 1.0
        converted = np.rint(np.clip(np.nan_to_num(data) * scale, 0, 255)).astype(np.uint8)
    else:
        raise TypeError(f"Unsupported raster dtype: {data.dtype}")
    return np.moveaxis(converted, 0, -1)

