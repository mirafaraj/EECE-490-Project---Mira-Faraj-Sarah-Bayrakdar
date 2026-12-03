import numpy as np
import pytest

from src.preprocess import to_rgb_uint8


def test_uint16_uses_fixed_dtype_scale():
    source = np.array([[[0, 65535]], [[32768, 0]], [[65535, 32768]]], dtype=np.uint16)
    result = to_rgb_uint8(source)
    assert result.shape == (1, 2, 3)
    np.testing.assert_array_equal(result[0, 0], [0, 128, 255])


def test_two_band_input_is_rejected():
    with pytest.raises(ValueError):
        to_rgb_uint8(np.zeros((2, 10, 10), dtype=np.uint8))

