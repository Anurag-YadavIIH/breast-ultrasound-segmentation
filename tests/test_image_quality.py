import math

import cv2
import numpy as np
import pytest

from sonoseg.metrics import image_quality as iq


def disk(shape: tuple[int, int] = (200, 200), r: int = 30) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (shape[1] // 2, shape[0] // 2), r, 1, -1)
    return m.astype(bool)


def test_cnr_known_value() -> None:
    rng = np.random.default_rng(0)
    mask = disk()
    vals = rng.normal(150, 10, mask.shape)
    vals[mask] = rng.normal(100, 10, mask.sum())
    img = np.clip(vals, 0, 255).astype(np.uint8)
    # |100 - 150| / sqrt(10^2 + 10^2) = 3.54
    assert iq.cnr(img, mask) == pytest.approx(50 / math.sqrt(200), rel=0.05)


def test_cnr_empty_mask_is_nan() -> None:
    assert math.isnan(iq.cnr(np.zeros((50, 50), np.uint8), np.zeros((50, 50), bool)))


def test_border_sharpness_sharp_vs_blurred() -> None:
    mask = disk()
    img = np.where(mask, 60, 180).astype(np.uint8)
    blurred = np.asarray(cv2.GaussianBlur(img, (0, 0), 3), dtype=np.uint8)
    sharp_score = iq.border_sharpness(img, mask)
    assert sharp_score == pytest.approx(1.0, abs=0.02)
    assert iq.border_sharpness(blurred, mask) < 0.85 * sharp_score


def test_border_sharpness_nan_without_contrast() -> None:
    mask = disk()
    assert math.isnan(iq.border_sharpness(np.full(mask.shape, 120, np.uint8), mask))


def test_speckle_stats() -> None:
    img = np.full((40, 40), 100, np.uint8)
    img[::2] = 120  # mean 110, std 10
    enl, si = iq.speckle_stats(img, (0, 0), 32)
    assert si == pytest.approx(10 / 110, rel=1e-6)
    assert enl == pytest.approx(110**2 / 100, rel=1e-6)


def test_background_patch_avoids_lesion_and_structure() -> None:
    rng = np.random.default_rng(1)
    img = rng.normal(120, 8, (200, 300)).clip(0, 255).astype(np.uint8)
    img[:, :100] = (60 + 60 * np.sin(np.arange(100) / 4)).astype(np.uint8)  # structured strip
    mask = np.zeros(img.shape, bool)
    mask[80:120, 200:240] = True
    y, x = iq.background_patch(img, mask, patch=32, stride=8, margin=20)  # type: ignore[misc]
    patch = np.zeros(img.shape, bool)
    patch[y : y + 32, x : x + 32] = True
    _, outside = iq.distances(mask)
    assert x >= 100  # not in the structured strip
    assert outside[patch].min() >= 20  # not near the lesion


def test_background_patch_rejects_black() -> None:
    assert iq.background_patch(np.zeros((100, 100), np.uint8), np.zeros((100, 100), bool)) is None


def test_select_arms_rule() -> None:
    stats = {
        "median": (0.10, 0.95),
        "srad": (0.30, 0.92),
        "nlm": (0.40, 0.80),  # best CNR but blurs the border: dropped
        "bilateral": (0.10, 0.99),  # ties median on CNR, wins on edge ratio
        "anisotropic": (float("nan"), 1.0),
    }
    chosen, cands = iq.select_arms(stats, edge_keep=0.9, n_arms=2)
    assert chosen == ["srad", "bilateral"]
    assert not next(c for c in cands if c.name == "nlm").kept
    assert not next(c for c in cands if c.name == "anisotropic").kept


def test_measure_same_with_precomputed_distances() -> None:
    rng = np.random.default_rng(2)
    mask = disk()
    img = np.where(mask, 70, 160).astype(np.uint8)
    img = np.clip(img + rng.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    cfg = iq.QualityConfig()
    a = iq.measure(img, mask, (0, 0), cfg)
    b = iq.measure(img, mask, (0, 0), cfg, iq.distances(mask))
    assert a == b
