"""The one interface every filter shares.

A filter is a function: uint8 grayscale image in, uint8 grayscale image of the same shape out,
with its parameters bound in advance. Why this shape: the segmentation study must be able to
swap one preprocessing step for another without touching any other code, and uint8 in/out
means every filter sees exactly what the U-Net will see.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]
Filter = Callable[[U8], U8]


def to_float(image: U8) -> F32:
    """uint8 [0, 255] to float32 [0, 1]."""
    return image.astype(np.float32) / 255.0


def to_u8(image: npt.NDArray[np.floating]) -> U8:
    """float [0, 1] to uint8 with rounding and clipping.

    Why round instead of truncate: truncation shifts every pixel down by half a grey level
    on average, which would bias the mean-based metrics (CNR, ENL) for float filters only.
    """
    return np.asarray(np.clip(np.rint(image * 255.0), 0, 255), dtype=np.uint8)


def check_input(image: U8) -> None:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"Expected 2-D uint8 image, got {image.dtype} with shape {image.shape}")
