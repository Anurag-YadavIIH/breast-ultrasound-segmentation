"""CLAHE: contrast-limited adaptive histogram equalisation (OpenCV).

The image is split into tiles (tile_grid x tile_grid). Each tile's histogram is clipped at
clip_limit times the average bin height, the excess is spread over all bins, and the tile is
equalised so its grey levels spread over the full range. Neighbouring tiles are blended
bilinearly so no tile borders show. Why clip: unclipped equalisation stretches a flat region's
narrow histogram over 0 to 255, which amplifies speckle. Not a denoiser: it changes contrast.
"""

import cv2
import numpy as np

from sonoseg.filters.base import U8, check_input


def clahe(image: U8, clip_limit: float = 2.0, tile_grid: int = 8) -> U8:
    check_input(image)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return np.asarray(op.apply(image), dtype=np.uint8)
