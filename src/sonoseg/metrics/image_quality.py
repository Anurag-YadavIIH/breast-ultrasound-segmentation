"""Image-quality metrics that use the lesion masks.

- ENL and speckle index in a homogeneous background patch: how much speckle is left.
- CNR between the lesion and a ring of tissue around it: how separable the lesion is.
- Border sharpness: how much of the lesion/background step survives right at the border.

The background patch is chosen once per image, on the RAW image, and the same location is
used for every filter. Why: if each filter chose its own "best" patch, a filter could look
smoother just because a different region was measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

U8 = npt.NDArray[np.uint8]
Bool = npt.NDArray[np.bool_]
F32 = npt.NDArray[np.float32]
NAN = float("nan")


def distances(mask: Bool) -> tuple[F32, F32]:
    """(inside, outside): each pixel's distance to the nearest pixel on the other side.

    A pixel on the mask border has inside distance 1. Outside pixels have inside distance 0,
    and the other way round.
    """
    m = mask.astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return np.asarray(inside, np.float32), np.asarray(outside, np.float32)


def background_patch(
    raw: U8,
    mask: Bool,
    patch: int = 32,
    stride: int = 8,
    margin: float = 20.0,
    smooth_sigma: float = 8.0,
    min_mean: float = 20.0,
    max_mean: float = 235.0,
) -> tuple[int, int] | None:
    """Top-left corner of the most homogeneous patch, or None if no patch qualifies.

    "Homogeneous" means the heavily smoothed image barely changes inside the patch: smoothing
    with sigma 8 px removes speckle grains, so what varies after smoothing is real structure
    (fascia, edges). We take the patch where that structure is smallest.
    Patches are rejected if they come within `margin` px of the lesion, or if their mean is
    near black (shadow, outside the scan) or near white, where ENL is not meaningful.
    Alternative: a hand-drawn region per image, like the original papers; impossible for 762
    images and not reproducible.
    """
    h, w = raw.shape
    if h < patch or w < patch:
        return None
    img = raw.astype(np.float32)
    smooth = cv2.GaussianBlur(img, (0, 0), smooth_sigma)
    k = (patch, patch)
    # Box filters give the mean of each patch centred on a pixel; we then read them at the
    # patch centres on a stride grid.
    mean_raw = cv2.boxFilter(img, cv2.CV_32F, k)
    mean_s = cv2.boxFilter(smooth, cv2.CV_32F, k)
    mean_s2 = cv2.boxFilter(smooth * smooth, cv2.CV_32F, k)
    structure = np.sqrt(np.maximum(mean_s2 - mean_s * mean_s, 0.0))
    _, outside = distances(mask)
    near_lesion = (outside < margin) if mask.any() else np.zeros_like(mask)
    near_u8 = near_lesion.astype(np.uint8)
    touches = cv2.boxFilter(near_u8.astype(np.float32), cv2.CV_32F, k, normalize=False) > 0

    best: tuple[float, int, int] | None = None
    half = patch // 2
    for cy in range(half, h - half + 1, stride):
        for cx in range(half, w - half + 1, stride):
            if touches[cy, cx] or not (min_mean <= mean_raw[cy, cx] <= max_mean):
                continue
            score = float(structure[cy, cx])
            if best is None or score < best[0]:
                best = (score, cy - half, cx - half)
    return None if best is None else (best[1], best[2])


def speckle_stats(image: U8, corner: tuple[int, int] | None, patch: int) -> tuple[float, float]:
    """(ENL, speckle index) in the patch.

    ENL = mean^2 / variance: higher means smoother (fully developed speckle on a linear
    envelope gives ENL near 3.66 for Rayleigh amplitude). Speckle index = std / mean: lower
    means smoother. They carry the same information; both are reported because papers use both.
    """
    if corner is None:
        return NAN, NAN
    y, x = corner
    p = image[y : y + patch, x : x + patch].astype(np.float64)
    mean, var = float(p.mean()), float(p.var())
    if mean <= 0:
        return NAN, NAN
    enl = mean * mean / var if var > 0 else float("inf")
    return enl, float(np.sqrt(var) / mean)


Dist = tuple[F32, F32]


def cnr(
    image: U8,
    mask: Bool,
    ring_inner: float = 5.0,
    ring_outer: float = 20.0,
    dist: Dist | None = None,
) -> float:
    """|mean(lesion) - mean(ring)| / sqrt(var(lesion) + var(ring)).

    The ring is tissue 5 to 20 px outside the lesion border. Why a gap of 5 px: hand-drawn
    borders are a few pixels off, so pixels right next to the border may belong to either side.
    """
    if not mask.any():
        return NAN
    _, outside = dist if dist is not None else distances(mask)
    ring = (outside >= ring_inner) & (outside <= ring_outer)
    if ring.sum() < 20:
        return NAN
    img = image.astype(np.float64)
    a, b = img[mask], img[ring]
    denom = np.sqrt(a.var() + b.var())
    return float(abs(a.mean() - b.mean()) / denom) if denom > 0 else NAN


def border_sharpness(
    image: U8,
    mask: Bool,
    near: tuple[float, float] = (1.0, 3.0),
    far: tuple[float, float] = (8.0, 15.0),
    min_far_step: float = 5.0,
    dist: Dist | None = None,
) -> float:
    """Step across the border measured close to it, divided by the step measured further away.

    near step = |mean(outside, 1 to 3 px) - mean(inside, 1 to 3 px)|
    far step  = |mean(outside, 8 to 15 px) - mean(inside, 8 to 15 px)|
    A sharp edge keeps most of its step right at the border (ratio near 1); blurring spreads
    the step out, so the near step shrinks while the far step stays (ratio drops).
    Why this and not a gradient at the border: speckle itself creates large gradients, so a
    filter that removes speckle would score as "losing edges" even if the lesion border is
    intact. Averaging over whole bands cancels speckle and keeps the border step.
    Returns nan if the lesion barely differs from its surroundings (far step < 5 grey levels),
    because the ratio is then mostly noise.
    """
    if not mask.any():
        return NAN
    inside, outside = dist if dist is not None else distances(mask)
    img = image.astype(np.float64)

    def step(lo: float, hi: float) -> float:
        a = img[(inside >= lo) & (inside <= hi)]
        b = img[(outside >= lo) & (outside <= hi)]
        if a.size < 10 or b.size < 10:
            return NAN
        return float(abs(b.mean() - a.mean()))

    far_step = step(*far)
    if not np.isfinite(far_step) or far_step < min_far_step:
        return NAN
    return step(*near) / far_step


@dataclass(frozen=True)
class QualityConfig:
    patch: int = 32
    patch_stride: int = 8
    patch_exclude_margin: float = 20.0
    ring_inner: float = 5.0
    ring_outer: float = 20.0
    near_band: tuple[float, float] = (1.0, 3.0)
    far_band: tuple[float, float] = (8.0, 15.0)
    min_far_step: float = 5.0


def measure(
    image: U8,
    mask: Bool,
    corner: tuple[int, int] | None,
    cfg: QualityConfig,
    dist: Dist | None = None,
) -> dict[str, float]:
    """All metrics for one filtered image.

    Pass dist (from distances(mask)) when measuring many filters on the same mask: the
    distance maps depend only on the mask, so computing them once per image instead of
    twice per filter removes most of the metric cost. Results are identical either way.
    """
    if dist is None and mask.any():
        dist = distances(mask)
    enl, si = speckle_stats(image, corner, cfg.patch)
    return {
        "enl": enl,
        "speckle_index": si,
        "cnr": cnr(image, mask, cfg.ring_inner, cfg.ring_outer, dist),
        "border_sharpness": border_sharpness(
            image, mask, cfg.near_band, cfg.far_band, cfg.min_far_step, dist
        ),
    }


@dataclass(frozen=True)
class ArmCandidate:
    name: str
    cnr_gain: float  # mean over lesion images of (filter CNR - raw CNR)
    edge_ratio: float  # mean filter border sharpness / mean raw border sharpness
    kept: bool
    reason: str


def select_arms(
    stats: dict[str, tuple[float, float]], edge_keep: float = 0.9, n_arms: int = 2
) -> tuple[list[str], list[ArmCandidate]]:
    """The pre-registered rule (PREREGISTRATION section 4).

    stats maps filter name to (mean CNR gain, edge ratio). Drop filters with edge ratio below
    edge_keep, rank the rest by CNR gain (ties broken by edge ratio), take the top n_arms.
    """
    candidates: list[ArmCandidate] = []
    for name, (gain, ratio) in stats.items():
        ok = bool(np.isfinite(ratio) and ratio >= edge_keep and np.isfinite(gain))
        reason = "kept" if ok else f"edge ratio {ratio:.3f} < {edge_keep}"
        candidates.append(ArmCandidate(name, gain, ratio, ok, reason))
    ranked = sorted((c for c in candidates if c.kept), key=lambda c: (-c.cnr_gain, -c.edge_ratio))
    chosen = [c.name for c in ranked[:n_arms]]
    return chosen, candidates
