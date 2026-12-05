"""Pad to square, resize to the network size, and undo both for predictions.

Why pad instead of stretching: BUSI aspect ratios range from 0.57 to 2.05 (Phase 1 audit), so
stretching every image to a square would distort lesion shapes by up to a factor of 2, and by a
different amount per image. Zero padding keeps shapes; the network learns that black borders
are background (BUSI already has black regions outside the scan).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

U8 = npt.NDArray[np.uint8]
Bool = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Geometry:
    """Enough to map a network-size prediction back to the original image."""

    height: int
    width: int
    side: int  # side of the padded square, max(height, width)
    top: int
    left: int


def geometry(height: int, width: int) -> Geometry:
    side = max(height, width)
    # Why centre the image in the square: the padding then splits evenly on both sides, so
    # neither edge of the image looks systematically different to the network.
    return Geometry(height, width, side, (side - height) // 2, (side - width) // 2)


def to_network(image: U8, mask: Bool, size: int) -> tuple[U8, Bool, Geometry]:
    """Original-size image and mask to size x size."""
    g = geometry(*image.shape)
    sq_img = np.zeros((g.side, g.side), np.uint8)
    sq_img[g.top : g.top + g.height, g.left : g.left + g.width] = image
    sq_mask = np.zeros((g.side, g.side), np.uint8)
    sq_mask[g.top : g.top + g.height, g.left : g.left + g.width] = mask
    # INTER_AREA for the image: it averages the pixels being merged, which is the correct way
    # to shrink (most BUSI images are 450 to 1000 px, so this is a downscale). Nearest for the
    # mask, so it stays binary.
    img = cv2.resize(sq_img, (size, size), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(sq_mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.asarray(img, np.uint8), np.asarray(msk, bool), g


def to_original(pred: Bool, g: Geometry) -> Bool:
    """Binary network-size prediction back to the original image size.

    Order follows PREREGISTRATION section 6: threshold first (done by the caller), then
    resize with nearest neighbour, then crop away the padding.
    """
    sq = cv2.resize(pred.astype(np.uint8), (g.side, g.side), interpolation=cv2.INTER_NEAREST)
    return np.asarray(sq[g.top : g.top + g.height, g.left : g.left + g.width], dtype=bool)
