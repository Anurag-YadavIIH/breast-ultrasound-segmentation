"""Bilateral filter (OpenCV).

Each pixel becomes a weighted mean of its neighbours, where the weight falls off with
distance (sigma_space) and with intensity difference (sigma_color). Across an edge the
intensity difference is large, so the other side gets little weight and the edge survives.
Limitation for speckle: sigma_color is a fixed grey-level difference, the same in dark and
bright tissue, so it treats speckle as if it were additive noise.
"""

import cv2
import numpy as np

from sonoseg.filters.base import U8, check_input


def bilateral(image: U8, d: int = 9, sigma_color: float = 40.0, sigma_space: float = 5.0) -> U8:
    check_input(image)
    return np.asarray(cv2.bilateralFilter(image, d, sigma_color, sigma_space), dtype=np.uint8)
