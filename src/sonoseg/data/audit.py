"""Per-image audit checks for BUSI.

Every check here is a heuristic that flags images for a human to look at. None of them is
ground truth, so the report calls their outputs "flagged", never "found" or "confirmed".
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import imagehash
import numpy as np
import numpy.typing as npt
from PIL import Image

U8 = npt.NDArray[np.uint8]
Bool = npt.NDArray[np.bool_]
Int = npt.NDArray[np.int64]


# ---------------------------------------------------------------- duplicates


def pixel_sha256(image: U8) -> str:
    """Hash of decoded pixels plus shape.

    Why pixels and not file bytes: two PNGs with identical pixels can differ in bytes
    (compression level, metadata). We care about identical content.
    """
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode())
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def phash_bits(image: U8, hash_size: int = 8) -> Bool:
    """64-bit perceptual hash (DCT of a 32x32 downscale, keep low frequencies).

    Why pHash: it survives rescaling, mild contrast changes and re-compression, which is
    how BUSI near-duplicates differ. Alternative: aHash/dHash are faster but less robust
    to contrast changes. Weakness: pHash misses heavily cropped copies, so we also keep
    a visual check sheet.
    """
    bits = imagehash.phash(Image.fromarray(image), hash_size=hash_size).hash
    return np.asarray(bits, dtype=bool).reshape(-1)


def hamming_matrix(bits: Bool) -> Int:
    """All-pairs Hamming distance. n=780 gives 780*780*64 booleans, about 39 MB, fine."""
    return np.asarray((bits[:, None, :] != bits[None, :, :]).sum(axis=2), dtype=np.int64)


def near_duplicate_pairs(dist: Int, threshold: int) -> list[tuple[int, int, int]]:
    """Pairs (i, j, distance) with i < j and distance <= threshold."""
    rows, cols = np.nonzero(np.triu(dist <= threshold, k=1))
    return [(int(i), int(j), int(dist[i, j])) for i, j in zip(rows, cols, strict=True)]


def cluster_pairs(n: int, pairs: list[tuple[int, int, int]]) -> list[int]:
    """Union-find: images linked by any chain of pairs share a cluster id.

    Why transitive: if A~B and B~C, all three must sit in one fold, or C leaks via B.
    Cluster ids are renumbered 0..k-1 in order of first appearance, for stable output.
    """
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving keeps trees shallow
            x = parent[x]
        return x

    for i, j, _ in pairs:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)

    renumber: dict[int, int] = {}
    return [renumber.setdefault(find(x), len(renumber)) for x in range(n)]


# ---------------------------------------------------------------- overlays


@dataclass(frozen=True)
class OverlayScore:
    color_frac: float  # pixels whose RGB channels disagree (coloured markers, Doppler)
    bright_blobs: int  # small saturated components (text glyphs, caliper crosses)


def overlay_score(
    color_image: U8, chroma_threshold: int = 40, bright_threshold: int = 240
) -> OverlayScore:
    """Two cheap signals for burned-in annotations.

    Why these two: B-mode tissue is grey, so any strongly coloured pixel is an overlay.
    White text and calipers are tiny, fully saturated blobs, while saturated tissue
    (e.g. a bright fascia line) forms larger, elongated regions. Alternative: OCR or a
    trained detector, which is more accurate but adds a heavy dependency and its own
    error rate. Known misses: grey or dim text, and markers that touch bright tissue.
    """
    if color_image.ndim == 2:
        color_frac = 0.0
        gray = color_image
    else:
        channels = color_image.astype(np.int16)
        chroma = channels.max(axis=2) - channels.min(axis=2)
        color_frac = float((chroma > chroma_threshold).mean())
        gray = np.asarray(cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    bright = (gray >= bright_threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    areas = stats[1:count, cv2.CC_STAT_AREA]
    # Why 3..300 px: smaller is single-pixel noise, larger is usually bright tissue.
    blobs = int(((areas >= 3) & (areas <= 300)).sum())
    return OverlayScore(color_frac=color_frac, bright_blobs=blobs)


# ---------------------------------------------------------------- masks


def dice(a: Bool, b: Bool) -> float:
    """Dice overlap. Two empty masks agree perfectly, so we return 1.0."""
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * float((a & b).sum()) / total


def mask_value_stats(raw_mask: U8) -> float:
    """Fraction of mask pixels that are neither 0 nor 255 (anti-aliasing or resizing)."""
    return float(((raw_mask != 0) & (raw_mask != 255)).mean())


@dataclass(frozen=True)
class AlignmentScore:
    best_dx: int
    best_dy: int
    gain: float  # edge score at best shift / edge score at zero shift; 1.0 means aligned


def alignment_score(image: U8, mask: Bool, max_shift: int = 12, step: int = 3) -> AlignmentScore:
    """Does the mask border sit on an image edge, or would a shifted mask fit better?

    Method: compute gradient magnitude of the blurred image, then the mean gradient along
    the mask border, for the mask shifted by (dx, dy) on a small grid. If a shifted border
    has clearly higher edge strength than the unshifted one, the mask may be misaligned.

    Why this and not "mask over dark pixels": lesions are often hypoechoic (dark), so dark
    pixels inside a mask are expected and tell us nothing about alignment.
    Limitation: lesions with weak or blurry borders give a flat score, so no flag.
    """
    if not mask.any():
        return AlignmentScore(0, 0, 1.0)
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)
    mask_u8 = mask.astype(np.uint8)
    border = (mask_u8 - cv2.erode(mask_u8, np.ones((3, 3), np.uint8))).astype(bool)
    ys, xs = np.nonzero(border)
    height, width = image.shape[:2]

    def edge_strength(dx: int, dy: int) -> float:
        y, x = ys + dy, xs + dx
        keep = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        return float(grad[y[keep], x[keep]].mean()) if keep.any() else 0.0

    base = edge_strength(0, 0)
    best = (0, 0, base)
    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            score = edge_strength(dx, dy)
            if score > best[2]:
                best = (dx, dy, score)
    gain = best[2] / base if base > 0 else 1.0
    return AlignmentScore(best_dx=best[0], best_dy=best[1], gain=gain)


def resize_mask(mask: Bool, shape: tuple[int, int]) -> Bool:
    """Nearest-neighbour resize, used only to compare masks of near-duplicate images."""
    # Why the keyword: the third positional argument of cv2.resize is the output buffer,
    # not the interpolation mode. Passing it positionally silently used the wrong method.
    resized = cv2.resize(
        mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return np.asarray(resized, dtype=bool)
