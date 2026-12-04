"""Non-local means (scikit-image).

Each pixel becomes a weighted mean of pixels whose surrounding patch looks similar, searched
within patch_distance. Similar patches anywhere nearby count, not just adjacent pixels.

Noise level: h = h_factor * sigma sets the filtering strength (0.8 is the scikit-image
documentation's suggestion). sigma is estimated per image, because BUSI comes from different
machines and settings.

Why not skimage's estimate_sigma: it assumes white noise (independent pixels) and measures
only the finest wavelet scale. Speckle grains span several pixels, so on synthetic speckle it
underestimated sigma about 20x and NLM did almost nothing (found on synthetic data on
2026-12-04, before any BUSI metric was computed). Instead we use a robust estimate of the
residual left after a 5x5 median: 1.4826 * MAD(image - median5(image)). 1.4826 turns a
median absolute deviation into a standard deviation for Gaussian data.
"""

import cv2
import numpy as np
from skimage.restoration import denoise_nl_means

from sonoseg.filters.base import U8, check_input, to_float, to_u8


def speckle_sigma(image: U8, ksize: int = 5) -> float:
    """Robust std of fine-scale fluctuations, in [0, 1] units."""
    residual = image.astype(np.float32) - cv2.medianBlur(image, ksize).astype(np.float32)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return max(1.4826 * mad / 255.0, 1e-4)


def nlm(image: U8, patch_size: int = 5, patch_distance: int = 6, h_factor: float = 0.8) -> U8:
    check_input(image)
    sigma = speckle_sigma(image)
    out = denoise_nl_means(
        to_float(image),
        h=h_factor * sigma,
        sigma=sigma,
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=True,
    )
    return to_u8(np.asarray(out))
