"""A tiny synthetic dataset laid out exactly like BUSI, so tests never need the real data.

Planted problems (each test checks the audit finds it):
    benign_2    pixel-identical copy of benign_1
    benign_3    rescaled + noisy copy of benign_1 (near-duplicate)
    malignant_2 near-duplicate of benign_4 with a different label (cross-class)
    benign_5    two mask files (two lesions)
    malignant_1 a yellow caliper marker burned in
    benign_6    mask shifted 10 px away from the lesion
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

U8 = np.ndarray


def speckle_image(rng: np.random.Generator, shape: tuple[int, int] = (160, 200)) -> U8:
    # Why Rayleigh: it is the envelope statistic of fully developed speckle (see Phase 1 notes).
    # Smoothing gives the grain a size, like a real resolution cell.
    raw = rng.rayleigh(scale=1.0, size=shape).astype(np.float32)
    raw = np.asarray(cv2.GaussianBlur(raw, (0, 0), 1.5), dtype=np.float32)
    img = np.clip(raw / raw.max() * 255 * 1.4, 0, 255)
    # Add large-scale structure so different images get different pHashes.
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    a, b = rng.uniform(0.02, 0.08, size=2)
    img *= 0.6 + 0.4 * np.sin(a * xx + rng.uniform(0, 6)) * np.cos(b * yy)
    return np.asarray(np.clip(img, 0, 255), dtype=np.uint8)


def lesion(img: U8, center: tuple[int, int], axes: tuple[int, int]) -> tuple[U8, U8]:
    out = img.copy()
    mask = np.zeros(img.shape, np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    out[mask > 0] = (out[mask > 0] * 0.15).astype(np.uint8)  # hypoechoic, like most lesions
    return out, mask


def save(path: Path, img: U8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Why RGB: BUSI images are stored as 3-channel PNGs.
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ok, buf = cv2.imencode(".png", rgb)
    assert ok
    buf.tofile(str(path))


def make_busi(root: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = root / "Dataset_BUSI_with_GT"
    cache: dict[str, tuple[U8, U8]] = {}

    def add(label: str, k: int, img: U8, masks: list[U8]) -> None:
        save(base / label / f"{label} ({k}).png", img)
        for m, mask in enumerate(masks):
            suffix = "_mask" if m == 0 else f"_mask_{m}"
            save(base / label / f"{label} ({k}){suffix}.png", mask)

    for label, n in (("benign", 8), ("malignant", 6), ("normal", 6)):
        for k in range(1, n + 1):
            img = speckle_image(rng)
            if label == "normal":
                add(label, k, img, [np.zeros(img.shape, np.uint8)])
                continue
            cx, cy = int(rng.integers(60, 140)), int(rng.integers(50, 110))
            img, mask = lesion(img, (cx, cy), (25, 18))
            cache[f"{label}_{k}"] = (img, mask)
            add(label, k, img, [mask])

    b1_img, b1_mask = cache["benign_1"]
    add("benign", 2, b1_img, [b1_mask])
    small = cv2.resize(b1_img, (180, 144))
    noisy = np.clip(small + rng.normal(0, 3, small.shape), 0, 255).astype(np.uint8)
    add("benign", 3, noisy, [cv2.resize(b1_mask, (180, 144), interpolation=cv2.INTER_NEAREST)])

    b4_img, b4_mask = cache["benign_4"]
    add("malignant", 2, b4_img, [b4_mask])

    img = speckle_image(rng)
    img, m1 = lesion(img, (60, 60), (20, 15))
    img, m2 = lesion(img, (150, 110), (18, 14))
    add("benign", 5, img, [m1, m2])

    m_img, m_mask = cache["malignant_1"]
    color = cv2.cvtColor(m_img, cv2.COLOR_GRAY2BGR)
    cv2.drawMarker(color, (20, 20), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)  # yellow caliper
    cv2.putText(color, "L 2.1cm", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    add("malignant", 1, color, [m_mask])

    b6_img, b6_mask = cache["benign_6"]
    add("benign", 6, b6_img, [np.roll(b6_mask, 10, axis=1)])
    return root


@pytest.fixture(scope="session")
def busi_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_busi(tmp_path_factory.mktemp("busi"))
