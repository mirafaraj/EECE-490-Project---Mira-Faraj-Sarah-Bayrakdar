import numpy as np

from src.deployment_api import segment_rgb


def test_segment_rgb_preserves_shape_and_counts():
    class Predictor:
        def __call__(self, tiles):
            result = np.zeros((len(tiles), 9, 512, 512), dtype=np.float32)
            result[:, 4] = 1
            return result

    rgb = np.zeros((533, 701, 3), dtype=np.uint8)
    mask, statistics = segment_rgb(rgb, Predictor(), batch_size=2)
    assert mask.shape == rgb.shape[:2]
    assert np.all(mask == 4)
    assert statistics["classes"][4]["pixel_count"] == 533 * 701
    assert sum(item["pixel_count"] for item in statistics["classes"]) == mask.size
