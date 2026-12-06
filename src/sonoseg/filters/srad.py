"""SRAD: speckle-reducing anisotropic diffusion (Yu and Acton, IEEE TIP 2002), in NumPy.

Each iteration:
1. For every pixel, take the differences to its 4 neighbours (north, south, west, east).
2. Compute q, the "instantaneous coefficient of variation": a local std/mean estimate made
   from the gradient and the Laplacian, both divided by the pixel value. Dividing by the
   pixel value is what makes SRAD suited to multiplicative speckle: the same relative
   fluctuation gives the same q in dark and bright tissue.
3. Compare q with q0, the coefficient of variation expected from pure speckle:
       c = 1 / (1 + (q^2 - q0^2) / (q0^2 (1 + q0^2)))
   q near q0 (only speckle) gives c near 1, so full smoothing; q much larger than q0 (an edge)
   gives c near 0, so no smoothing. c is clipped to [0, 1].
4. Diffuse: I += (dt) * (cN*dN + cS*dS + cW*dW + cE*dE), with dt = lam / 4.
5. Let q0 shrink as q0(t) = q0 * exp(-rho * t), so later iterations smooth less.

Design choices (and the alternatives):
- q0 is estimated once from the image as the median local coefficient of variation in
  window x window boxes. The paper uses a hand-picked homogeneous region; we cannot pick by
  hand for 762 images, and the median is robust because most pixels are tissue, not edges.
- float32 throughout, so the Phase 6 C++ version can match it bit for bit in spirit (same
  precision, same order of operations).
- Edge replication at the image border (Neumann boundary): no intensity flows in or out.
- Runs on the log-compressed BUSI pixels, since the raw envelope is not available. This
  weakens the multiplicative assumption and is listed as a limitation.
"""

from __future__ import annotations

import cv2
import numpy as np

from sonoseg.filters.base import F32, U8, check_input, to_float, to_u8

EPS = np.float32(1e-3)  # floor so dividing by the pixel value is safe in black regions


def estimate_q0(image: F32, window: int = 5, min_mean: float = 0.05) -> float:
    """Median local coefficient of variation, ignoring near-black pixels.

    Why ignore near-black: the black area outside the scan sector has mean near 0, where
    std/mean is meaningless and would dominate the median.
    """
    mean = cv2.boxFilter(image, cv2.CV_32F, (window, window))
    mean_sq = cv2.boxFilter(image * image, cv2.CV_32F, (window, window))
    var = np.maximum(mean_sq - mean * mean, 0.0)
    keep = mean > min_mean
    if not keep.any():
        return 0.1
    cv = np.sqrt(var[keep]) / mean[keep]
    return float(np.median(cv))


def srad_step(img: F32, q0_sq: float, lam: float) -> F32:
    """One SRAD iteration. Kept separate so tests and the C++ port can compare single steps."""
    p = np.pad(img, 1, mode="edge")
    center = p[1:-1, 1:-1]
    d_n = p[:-2, 1:-1] - center
    d_s = p[2:, 1:-1] - center
    d_w = p[1:-1, :-2] - center
    d_e = p[1:-1, 2:] - center

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g2 = (d_n * d_n + d_s * d_s + d_w * d_w + d_e * d_e) / (center * center)
        lap = (d_n + d_s + d_w + d_e) / center
        num = 0.5 * g2 - (lap * lap) / 16.0
        den = (1.0 + 0.25 * lap) ** 2
        q_sq = num / den
        c = 1.0 / (1.0 + (q_sq - q0_sq) / (q0_sq * (1.0 + q0_sq)))
    # Why nan_to_num then clip: a zero denominator gives inf or nan; inf means "huge q",
    # i.e. an edge, so it must become c = 0 (no smoothing), never spread nan.
    c = np.clip(np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0).astype(np.float32)

    # South and east fluxes use the neighbour's c, north and west use this pixel's c. This
    # asymmetric scheme (from the paper's reference code) makes flux between two pixels use
    # the same coefficient seen from both sides, so total intensity is conserved.
    cp = np.pad(c, 1, mode="edge")
    c_s = cp[2:, 1:-1]
    c_e = cp[1:-1, 2:]
    div = c * d_n + c_s * d_s + c * d_w + c_e * d_e
    out = img + np.float32(0.25 * lam) * div
    return np.asarray(np.maximum(out, EPS), dtype=np.float32)


def cpp_available() -> bool:
    """True if the compiled C++ extension (cpp/srad.cpp) is installed."""
    try:
        from sonoseg import _srad_cpp  # noqa: F401
    except ImportError:
        return False
    return True


def srad(
    image: U8,
    iterations: int = 50,
    lam: float = 0.5,
    rho: float = 1.0 / 6.0,
    window: int = 5,
    backend: str = "numpy",
) -> U8:
    """Apply SRAD. lam must be <= 1 for stability (each pixel moves at most lam/4 per
    neighbour difference, so with c <= 1 the update never overshoots).

    backend "numpy" (default, used by Phases 2 and 3) or "cpp" (Phase 6, same maths in C++).
    Both start from the same q0, estimated here in NumPy, so they can be compared directly.
    """
    check_input(image)
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    img = np.maximum(to_float(image), EPS)
    q0 = estimate_q0(img, window)
    if backend == "cpp":
        from sonoseg import _srad_cpp

        return to_u8(_srad_cpp.srad_iterations(img, q0, iterations, lam, rho))
    if backend != "numpy":
        raise ValueError(f"backend must be 'numpy' or 'cpp', not {backend!r}")
    dt = 0.25 * lam
    for k in range(iterations):
        q0_t = q0 * np.exp(-rho * k * dt)
        img = srad_step(img, float(q0_t * q0_t), lam)
    return to_u8(img)


def srad_float(
    image: U8,
    backend: str,
    iterations: int = 50,
    lam: float = 0.5,
    rho: float = 1.0 / 6.0,
    window: int = 5,
) -> F32:
    """Like srad() but returns the float32 result before rounding, for exact comparisons."""
    img = np.maximum(to_float(image), EPS)
    q0 = estimate_q0(img, window)
    if backend == "cpp":
        from sonoseg import _srad_cpp

        return _srad_cpp.srad_iterations(img, q0, iterations, lam, rho)
    dt = 0.25 * lam
    for k in range(iterations):
        q0_t = q0 * np.exp(-rho * k * dt)
        img = srad_step(img, float(q0_t * q0_t), lam)
    return img
