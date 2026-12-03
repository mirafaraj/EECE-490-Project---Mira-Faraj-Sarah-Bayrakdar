import numpy as np
import pytest

from src.tiling import tile_starts, tiled_logits


def test_tile_starts_cover_final_edge_once():
    assert tile_starts(1000, 512, 96) == [0, 416, 488]
    assert tile_starts(300, 512, 96) == [0]


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        tile_starts(100, 64, 64)


def test_tiled_blending_has_complete_seam_free_coverage():
    height, width, tile_size = 173, 219, 64
    yy, xx = np.indices((height, width))
    image = np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)

    def predictor(batch):
        # A spatially constant result is unchanged by any overlap/blend pattern.
        logits = np.zeros((len(batch), 3, tile_size, tile_size), dtype=np.float32)
        logits[:, 0] = 1.25
        logits[:, 1] = -2.0
        logits[:, 2] = 0.5
        return logits

    result = tiled_logits(
        image,
        predictor,
        num_classes=3,
        tile_size=tile_size,
        overlap=16,
        batch_size=3,
    )
    assert result.shape == (3, height, width)
    np.testing.assert_allclose(result[0], 1.25, atol=1e-6)
    np.testing.assert_allclose(result[1], -2.0, atol=1e-6)
    np.testing.assert_allclose(result[2], 0.5, atol=1e-6)
    assert np.isfinite(result).all()


def test_small_image_is_edge_padded_not_resized():
    image = np.zeros((17, 23, 3), dtype=np.uint8)
    seen = []

    def predictor(batch):
        seen.append(batch.copy())
        return np.zeros((len(batch), 2, 32, 32), dtype=np.float32)

    result = tiled_logits(image, predictor, num_classes=2, tile_size=32, overlap=8)
    assert result.shape == (2, 17, 23)
    assert seen[0].shape == (1, 32, 32, 3)

