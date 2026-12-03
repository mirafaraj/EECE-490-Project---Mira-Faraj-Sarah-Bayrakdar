import numpy as np

from src.evaluate import confusion_matrix, metrics_from_confusion


def test_confusion_matrix_orientation_and_ignore():
    truth = np.array([[0, 1, 1], [2, 2, 255]])
    pred = np.array([[0, 1, 2], [2, 0, 1]])
    matrix = confusion_matrix(truth, pred, num_classes=3, ignore_values=(255,))
    assert matrix.tolist() == [[1, 0, 0], [0, 1, 1], [1, 0, 1]]


def test_metrics_known_values():
    matrix = np.array([[5, 1], [2, 2]])
    result = metrics_from_confusion(matrix, [0, 1])
    assert result["pixel_accuracy"] == 0.7
    assert np.isclose(result["per_class"][0]["iou"], 5 / 8)
    assert np.isclose(result["per_class"][1]["iou"], 2 / 5)
    assert np.isclose(result["miou"], (5 / 8 + 2 / 5) / 2)
