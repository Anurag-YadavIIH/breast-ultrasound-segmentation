import math

import numpy as np
import pytest

from sonoseg.metrics.segmentation import dice, hd95, iou


def square(y: int, x: int, size: int = 20, shape: tuple[int, int] = (100, 100)) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[y : y + size, x : x + size] = True
    return m


def test_dice_and_iou_known_values() -> None:
    a, b = square(10, 10), square(10, 20)  # overlap 20x10 = 200 of 400 each
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(a, b) == pytest.approx(200 / 600)


def test_empty_prediction_scores_zero() -> None:
    assert dice(np.zeros((10, 10), bool), square(0, 0, 5, (10, 10))) == 0.0


def test_hd95_of_shifted_square() -> None:
    # Shifting by 3 px moves the far edges by exactly 3 px.
    assert hd95(square(10, 10), square(10, 13)) == pytest.approx(3.0)


def test_hd95_identical_is_zero_and_empty_is_nan() -> None:
    assert hd95(square(5, 5), square(5, 5)) == 0.0
    assert math.isnan(hd95(np.zeros((100, 100), bool), square(5, 5)))
