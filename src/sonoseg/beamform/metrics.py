"""Image-quality metrics for beamformed images: FWHM of point targets and cyst CNR."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


def fwhm(profile: F64, spacing: float) -> float:
    """Full width at half maximum of a single peak, with linear interpolation between samples.

    Half maximum of the ENVELOPE (linear amplitude) is the -6 dB width. Returns nan if the
    profile does not fall below half maximum on both sides of the peak.
    """
    p = np.asarray(profile, float)
    k = int(np.argmax(p))
    half = p[k] / 2
    left = np.flatnonzero(p[:k] < half)
    right = np.flatnonzero(p[k:] < half)
    if left.size == 0 or right.size == 0:
        return float("nan")
    i = left[-1]  # last sample below half on the left; crossing is between i and i+1
    xl = i + (half - p[i]) / (p[i + 1] - p[i])
    j = k + right[0]  # first sample below half on the right; crossing between j-1 and j
    xr = (j - 1) + (p[j - 1] - half) / (p[j - 1] - p[j])
    return float((xr - xl) * spacing)


def cyst_cnr(env: F64, x: F64, z: F64, cx: float, cz: float, r: float) -> dict[str, float]:
    """CNR, contrast and background speckle SNR for an anechoic cyst.

    Inside: within 0.8 r (stays clear of the blurred border). Background: ring from 1.2 r to
    1.8 r. CNR = |mean_in - mean_bg| / sqrt(var_in + var_bg) on the linear envelope (same
    definition as Phase 2). Contrast = 20 log10(mean_in / mean_bg), more negative is darker.
    Speckle SNR = mean_bg / std_bg: about 1.91 for fully developed speckle (Rayleigh), a check
    that the simulated background really is speckle.
    """
    zz, xx = np.meshgrid(z, x, indexing="ij")
    d = np.hypot(xx - cx, zz - cz)
    inside = env[d <= 0.8 * r]
    bg = env[(d >= 1.2 * r) & (d <= 1.8 * r)]
    with np.errstate(divide="ignore"):  # a perfectly black inside gives -inf dB, which is correct
        contrast = float(20 * np.log10(inside.mean() / bg.mean()))
    return {
        "cnr": float(abs(inside.mean() - bg.mean()) / np.sqrt(inside.var() + bg.var())),
        "contrast_db": contrast,
        "speckle_snr": float(bg.mean() / bg.std()),
    }


def peak_sidelobe_db(profile: F64) -> float:
    """Highest side lobe relative to the main peak, in dB (more negative is better).

    The main lobe is the region between the first local minimum on each side of the peak;
    the side-lobe level is the largest value outside it. Why this metric too: FWHM only sees
    the main lobe, and a sparse set of compounding angles can make the main lobe narrower while
    raising the side lobes, which FWHM would report as pure improvement.
    """
    p = np.asarray(profile, float)
    k = int(np.argmax(p))
    left = k
    while left > 0 and p[left - 1] <= p[left]:
        left -= 1
    right = k
    while right < len(p) - 1 and p[right + 1] <= p[right]:
        right += 1
    outside = np.concatenate([p[:left], p[right + 1 :]])
    if outside.size == 0:
        return float("nan")
    return float(20 * np.log10(outside.max() / p[k]))
