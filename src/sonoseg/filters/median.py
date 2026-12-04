"""Median filter (OpenCV).

Why it is a baseline: a median ignores outliers, so it removes bright and dark speckle
grains while keeping step edges sharper than a mean filter. It knows nothing about speckle
statistics, which is the point of including it.
"""

import cv2
import numpy as np

from sonoseg.filters.base import U8, check_input


def median(image: U8, ksize: int = 5) -> U8:
    check_input(image)
    if ksize % 2 == 0 or ksize < 3:
        raise ValueError("ksize must be an odd integer >= 3")
    return np.asarray(cv2.medianBlur(image, ksize), dtype=np.uint8)
