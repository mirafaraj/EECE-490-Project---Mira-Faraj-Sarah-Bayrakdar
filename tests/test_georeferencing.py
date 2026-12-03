import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.geospatial import (
    class_statistics,
    read_geotiff,
    square_meters_per_pixel,
    write_class_geotiff,
    write_statistics,
)


def test_geotiff_round_trip_preserves_grid_and_nodata(tmp_path):
    source_path = tmp_path / "source.tif"
    output_path = tmp_path / "classes.tif"
    transform = from_origin(500000.0, 3760000.0, 0.5, 0.5)
    data = np.full((3, 37, 53), 127, dtype=np.uint8)
    data[:, :4, :5] = 0
    with rasterio.open(
        source_path,
        "w",
        driver="GTiff",
        width=53,
        height=37,
        count=3,
        dtype="uint8",
        crs="EPSG:32636",
        transform=transform,
        nodata=0,
    ) as target:
        target.write(data)

    rgb, valid, metadata = read_geotiff(source_path)
    classes = np.full((37, 53), 8, dtype=np.uint8)
    write_class_geotiff(output_path, classes, valid, metadata)
    with rasterio.open(source_path) as source, rasterio.open(output_path) as output:
        assert output.width == source.width
        assert output.height == source.height
        assert output.crs == source.crs
        assert output.transform == source.transform
        assert output.bounds == source.bounds
        assert output.res == source.res
        assert output.nodata == 255
        result = output.read(1)
        assert np.all(result[:4, :5] == 255)
        assert np.all(result[4:, 5:] == 8)
    assert rgb.shape == (37, 53, 3)


def test_area_only_reported_for_projected_crs(tmp_path):
    projected = tmp_path / "projected.tif"
    geographic = tmp_path / "geographic.tif"
    for path, crs, transform in (
        (projected, "EPSG:32636", from_origin(0, 10, 2, 3)),
        (geographic, "EPSG:4326", from_origin(35, 34, 0.001, 0.001)),
    ):
        with rasterio.open(path, "w", driver="GTiff", width=4, height=3, count=3, dtype="uint8", crs=crs, transform=transform) as target:
            target.write(np.ones((3, 3, 4), dtype=np.uint8))
    _, projected_valid, projected_meta = read_geotiff(projected)
    _, geographic_valid, geographic_meta = read_geotiff(geographic)
    assert square_meters_per_pixel(projected_meta) == 6.0
    assert square_meters_per_pixel(geographic_meta) is None
    classes = np.zeros((3, 4), dtype=np.uint8)
    assert class_statistics(classes, projected_valid, projected_meta)[0]["area_square_meters"] == 72.0
    assert class_statistics(classes, geographic_valid, geographic_meta)[0]["area_square_meters"] is None


def test_statistics_are_valid_json_and_csv(tmp_path):
    classes = np.array([[0, 1], [1, 8]], dtype=np.uint8)
    rows = class_statistics(classes, np.ones((2, 2), dtype=bool))
    json_path, csv_path = write_statistics(tmp_path / "areas", rows)
    assert json.loads(json_path.read_text())[1]["pixel_count"] == 2
    assert "area_square_meters" in csv_path.read_text()

