"""Create a small, legal synthetic checkerboard GeoTIFF for smoke tests."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

path = Path("assets/synthetic_checkerboard.tif")
path.parent.mkdir(parents=True, exist_ok=True)
height, width = 733, 997
yy, xx = np.indices((height, width))
checker = (((xx // 64) + (yy // 64)) % 2 * 255).astype(np.uint8)
rgb = np.stack((checker, np.roll(checker, 32, axis=1), 255 - checker))
with rasterio.open(
    path,
    "w",
    driver="GTiff",
    width=width,
    height=height,
    count=3,
    dtype="uint8",
    crs="EPSG:32636",
    transform=from_origin(500000, 3760000, 0.5, 0.5),
    compress="deflate",
) as target:
    target.write(rgb)
print(path)

